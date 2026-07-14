from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
import uuid

from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.api.routes import chat as chat_routes
from app.core.config import settings
from app.db.document_store import list_documents
from app.db.user_store import get_user_by_username
from app.main import app
from app.schemas.auth import UserIdentity
from app.services.auth_service import create_session, revoke_session
from app.services.document_evidence_status import DocumentEvidenceStatusType
from app.services.llm_service import GenerationDiagnostics
from app.services.session_service import clear_history, get_history


OWNER_EMAIL = "rag-eval@test.my"
SHIELD_DOCUMENT_ID = "7cad6f3c-b262-5f3e-82ba-08aa0ce66f31"


@dataclass(frozen=True)
class ValidationCase:
    case_id: str
    question: str
    expected_intent: str
    expected_route: str
    expected_scope: str
    expected_document_count: int
    expected_markers: tuple[str, ...] = ()
    forbidden_markers: tuple[str, ...] = ()
    document_id: str = ""
    deterministic_analysis: bool = False
    retrieval_called: bool = False
    unsupported_guard: bool = False


CASES = (
    ValidationCase(
        case_id="shield_revenue_2024",
        question="What was Shield Plus revenue in 2024?",
        expected_intent="exact_metric",
        expected_route="deterministic_financial_analysis",
        expected_scope="single_document",
        expected_document_count=1,
        expected_markers=("revenue", "25,258"),
        deterministic_analysis=True,
    ),
    ValidationCase(
        case_id="shield_profit_before_tax_change",
        question="How did Shield-Plus profit before tax change from 2023 to 2024?",
        expected_intent="comparative_metric",
        expected_route="deterministic_financial_analysis",
        expected_scope="single_document",
        expected_document_count=1,
        expected_markers=("profit before tax", "-13,171"),
        deterministic_analysis=True,
    ),
    ValidationCase(
        case_id="shield_main_liabilities",
        question=(
            "What are the company's main liabilities in 2024, and how did the major "
            "liability items change compared with 2023?"
        ),
        expected_intent="single_doc_analysis",
        expected_route="deterministic_financial_analysis",
        expected_scope="explicit_document",
        expected_document_count=1,
        expected_markers=(
            "current liabilities",
            "trade and other payables",
            "amount due to director",
        ),
        forbidden_markers=("no liability information",),
        document_id=SHIELD_DOCUMENT_ID,
        deterministic_analysis=True,
    ),
    ValidationCase(
        case_id="shield_financial_performance",
        question=(
            "Compare the company's 2024 and 2023 financial performance using revenue, "
            "profit or loss before tax, total assets and major liabilities. Highlight the "
            "most important changes."
        ),
        expected_intent="single_doc_analysis",
        expected_route="deterministic_financial_analysis",
        expected_scope="explicit_document",
        expected_document_count=1,
        expected_markers=("revenue", "profit before tax", "current liabilities"),
        document_id=SHIELD_DOCUMENT_ID,
        deterministic_analysis=True,
    ),
    ValidationCase(
        case_id="shield_liquidity_profitability",
        question="Assess Shield-Plus liquidity and profitability between 2023 and 2024.",
        expected_intent="single_doc_analysis",
        expected_route="deterministic_financial_analysis",
        expected_scope="single_document",
        expected_document_count=1,
        expected_markers=("revenue", "profit before tax", "current liabilities"),
        deterministic_analysis=True,
    ),
    ValidationCase(
        case_id="shield_financial_position",
        question=(
            "Summarize the company's total assets, equity and major liabilities for 2024 "
            "and 2023."
        ),
        expected_intent="single_doc_analysis",
        expected_route="deterministic_financial_analysis",
        expected_scope="explicit_document",
        expected_document_count=1,
        expected_markers=("current liabilities", "amount due to director"),
        document_id=SHIELD_DOCUMENT_ID,
        deterministic_analysis=True,
    ),
    ValidationCase(
        case_id="fine_batik_other_payables",
        question="What are Fine Batik's other payables made up of?",
        expected_intent="note_explanation",
        expected_route="note_table_retrieval",
        expected_scope="single_document",
        expected_document_count=1,
        expected_markers=("other payables",),
        retrieval_called=True,
    ),
    ValidationCase(
        case_id="multi_document_metrics",
        question=(
            "Compare the uploaded companies using revenue, profit or loss before tax, "
            "total assets and major liabilities. Clearly separate the results by company "
            "and reporting period."
        ),
        expected_intent="multi_doc_comparison",
        expected_route="deterministic_financial_analysis",
        expected_scope="multi_document",
        expected_document_count=6,
        expected_markers=("Shield-Plus.pdf", "FINE BATIK SDN. BHD."),
        deterministic_analysis=True,
    ),
    ValidationCase(
        case_id="multi_document_strengths_risks",
        question=(
            "Compare the uploaded companies' financial strengths and risks using liquidity, "
            "profitability, asset position and major liabilities. Distinguish clearly between "
            "document facts and interpretation."
        ),
        expected_intent="multi_doc_comparison",
        expected_route="deterministic_financial_analysis",
        expected_scope="multi_document",
        expected_document_count=6,
        expected_markers=("Shield-Plus.pdf", "RAHSIA HERBAL SDN. BHD."),
        deterministic_analysis=True,
    ),
    ValidationCase(
        case_id="unsupported_ebitda_2024",
        question="What was EBITDA in 2024?",
        expected_intent="unsupported_metric",
        expected_route="unsupported_metric_guard",
        expected_scope="ambiguous",
        expected_document_count=6,
        expected_markers=("EBITDA",),
        forbidden_markers=("upload a document", "profit before tax"),
        unsupported_guard=True,
    ),
    ValidationCase(
        case_id="bezlife_metric_clarification",
        question="What was BEZLIFE in 2024?",
        expected_intent="metric_clarification",
        expected_route="metric_clarification",
        expected_scope="single_document",
        expected_document_count=1,
        expected_markers=("financial metric",),
    ),
)
CASE_BY_ID = {case.case_id: case for case in CASES}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one content-safe Feature #85 production QA validation case."
    )
    parser.add_argument("--case", choices=tuple(CASE_BY_ID), required=True)
    parser.add_argument("--mode", choices=("local", "live"), default="local")
    parser.add_argument("--owner-email", default=OWNER_EMAIL)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reset-report", action="store_true")
    return parser.parse_args()


def _mock_stream_answer(
    _context_chunks,
    _question,
    _history,
    *,
    document_evidence_status=None,
    **_kwargs,
):
    if document_evidence_status is not None:
        if (
            document_evidence_status.status
            == DocumentEvidenceStatusType.METRIC_CLARIFICATION_NEEDED
        ):
            content = "Please specify which financial metric you want for 2024."
        else:
            content = (
                "I searched the uploaded document context but could not find a reported "
                "EBITDA figure for 2024."
            )
    elif "made up of" in _question.casefold():
        content = "The note reports other payables and identifies the disclosed components."
    else:
        content = "Grounded interpretation based on the supported document figures."
    yield content
    return GenerationDiagnostics.completed_for_test(content)


def _parse_sse(response_text: str) -> list[dict]:
    payloads = []
    for block in response_text.replace("\r\n", "\n").split("\n\n"):
        if not block.startswith("data: ") or block == "data: [DONE]":
            continue
        payload = block[6:]
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            payloads.append(parsed)
    return payloads


def _markdown_tables_complete(content: str) -> bool:
    lines = content.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    table_blocks: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if line.lstrip().startswith("|"):
            current.append(line.strip())
        elif current:
            table_blocks.append(current)
            current = []
    if current:
        table_blocks.append(current)
    return all(
        len(block) >= 2
        and all(line.endswith("|") for line in block)
        and any(re.match(r"^\|(?:\s*:?-+:?\s*\|)+$", line) for line in block[1:2])
        for block in table_blocks
    )


def _assistant_content(session_id: str, user_id: str) -> str:
    return next(
        (
            str(message.get("content") or "")
            for message in reversed(get_history(session_id, user_id))
            if message.get("role") == "assistant"
        ),
        "",
    )


def _latest_event(events: list[tuple[str, dict]], names: tuple[str, ...]) -> dict:
    return next(
        (fields for event, fields in reversed(events) if event in names),
        {},
    )


def _evaluate_case(case: ValidationCase, content: str, record: dict) -> list[str]:
    failures = []
    expected = {
        "intent": case.expected_intent,
        "route": case.expected_route,
        "scope": case.expected_scope,
        "resolved_document_count": case.expected_document_count,
        "deterministic_analysis_called": case.deterministic_analysis,
        "generic_retrieval_called": case.retrieval_called,
        "unsupported_guard_called": case.unsupported_guard,
    }
    for field, value in expected.items():
        if record.get(field) != value:
            failures.append(f"{field}_mismatch")
    lowered = content.casefold()
    if any(marker.casefold() not in lowered for marker in case.expected_markers):
        failures.append("expected_grounded_content_missing")
    if any(marker.casefold() in lowered for marker in case.forbidden_markers):
        failures.append("forbidden_content_present")
    if case.unsupported_guard:
        if re.search(
            r"\bEBITDA\b\s*(?:was|is|=|:)\s*\(?-?\d",
            content,
            re.IGNORECASE,
        ):
            failures.append("unsupported_metric_value_asserted")
        if re.search(
            r"\b(?:substitute|use)\b[^.\n]*\b(?:profit before tax|EBIT|operating profit)\b",
            content,
            re.IGNORECASE,
        ):
            failures.append("unsupported_metric_substitution")
    if case.deterministic_analysis and case.expected_document_count == 1:
        if "cross-company note" in lowered:
            failures.append("single_document_cross_company_note")
    if case.deterministic_analysis and re.search(
        r"(?m)^\|\s*[^|]+\|\s*\(?-?\d",
        content,
    ) is None:
        failures.append("quantitative_table_missing")
    if not record.get("response_complete"):
        failures.append("response_incomplete")
    if not record.get("markdown_tables_complete"):
        failures.append("markdown_table_incomplete")
    if not record.get("persistence_frontend_lengths_match"):
        failures.append("persistence_frontend_length_mismatch")
    if not record.get("backend_frontend_lengths_match"):
        failures.append("backend_frontend_length_mismatch")
    finish_reason = record.get("provider_finish_reason")
    if finish_reason not in {"stop", "eos_token", "end_turn"} and not record.get(
        "deterministic_fallback_used"
    ):
        failures.append("provider_completion_not_confirmed")
    return failures


def run_case(case: ValidationCase, *, mode: str, owner_email: str) -> dict:
    user_row = get_user_by_username(owner_email)
    if user_row is None:
        raise RuntimeError("Validation owner was not found.")
    user_id = str(user_row["user_id"])
    indexed_documents = [
        document
        for document in list_documents(user_id)
        if document.get("status") == "indexed"
    ]
    if len(indexed_documents) != 6:
        raise RuntimeError("Expected six indexed validation documents.")

    user = UserIdentity(user_id=user_id, email=owner_email)
    auth_token = create_session(user)
    session_id = f"feature85-{mode}-{case.case_id}-{uuid.uuid4().hex}"
    events: list[tuple[str, dict]] = []
    original_log_event = chat_routes.log_event
    original_stream_answer = chat_routes.stream_answer
    original_embed_text = chat_routes.embed_text
    original_recall = chat_routes._recall_memory_context
    original_store = chat_routes._store_memory_candidate
    chat_routes.log_event = (
        lambda _logger, event, *_args, **fields: events.append((event, fields))
    )
    chat_routes._recall_memory_context = lambda *_args: []
    chat_routes._store_memory_candidate = lambda *_args: None
    if mode == "local":
        chat_routes.stream_answer = _mock_stream_answer
        chat_routes.embed_text = lambda _text: [1.0] + [0.0] * (
            settings.EMBEDDING_DIMENSION - 1
        )

    try:
        payload = {
            "question": case.question,
            "session_id": session_id,
            "use_user_documents": True,
            "top_k": 5,
        }
        if case.document_id:
            payload["document_id"] = case.document_id
        with TestClient(app) as client:
            response = client.post(
                "/api/chat/stream",
                headers={"Authorization": f"Bearer {auth_token}"},
                json=payload,
            )
        payloads = _parse_sse(response.text)
        done_events = [item for item in payloads if item.get("type") == "done"]
        error_events = [item for item in payloads if item.get("type") == "error"]
        done = done_events[-1] if done_events else {}
        frontend_content = str(done.get("content") or "")
        persisted_content = _assistant_content(session_id, user_id)
        orchestration = _latest_event(events, ("chat.orchestration_resolved",))
        route = _latest_event(events, ("chat.financial_route",))
        final_context = _latest_event(events, ("chat.final_prompt_context",))
        completion = _latest_event(
            events,
            (
                "chat.stream_completed",
                "chat.stream_completed_with_deterministic_fallback",
                "chat.stream_interrupted",
                "chat.stream_failed",
                "chat.retrieval_fallback",
            ),
        )
        backend_length = completion.get("accumulated_output_character_count")
        frontend_length = len(frontend_content)
        persisted_length = len(persisted_content)
        record = {
            "case_id": case.case_id,
            "mode": mode,
            "http_status": response.status_code,
            "indexed_document_count": route.get(
                "indexed_document_count", len(indexed_documents)
            ),
            "scope": orchestration.get("scope"),
            "scope_source": orchestration.get("scope_source"),
            "selected_document_ids": orchestration.get("resolved_document_ids", []),
            "resolved_document_count": orchestration.get("resolved_document_count"),
            "entity": orchestration.get("resolved_entity"),
            "requested_metrics": orchestration.get("requested_metrics", []),
            "requested_years": orchestration.get("requested_years", []),
            "intent": orchestration.get("intent"),
            "route": orchestration.get("route"),
            "deterministic_analysis_called": orchestration.get(
                "deterministic_analysis_called", False
            ),
            "generic_retrieval_called": orchestration.get(
                "generic_retrieval_called", False
            ),
            "evidence_ids": final_context.get("chunk_ids", []),
            "available_requested_metrics_by_document": orchestration.get(
                "available_requested_metrics_by_document", {}
            ),
            "unavailable_requested_metrics_by_document": orchestration.get(
                "unavailable_requested_metrics_by_document", {}
            ),
            "unsupported_guard_called": orchestration.get(
                "unsupported_guard_called", False
            ),
            "unsupported_guard_result": orchestration.get(
                "unsupported_guard_result", "not_applied"
            ),
            "fallback_reason": orchestration.get("fallback_reason"),
            "provider_finish_reason": completion.get("provider_finish_reason"),
            "output_token_count": completion.get("generated_token_count"),
            "backend_accumulated_character_count": backend_length,
            "persisted_assistant_message_character_count": persisted_length,
            "frontend_received_character_count": frontend_length,
            "persistence_frontend_lengths_match": persisted_length == frontend_length,
            "backend_frontend_lengths_match": backend_length == frontend_length,
            "response_complete": (
                response.status_code == 200
                and len(done_events) == 1
                and not error_events
                and done.get("completion_status") == "completed"
            ),
            "markdown_tables_complete": (
                not chat_routes._has_incomplete_markdown(frontend_content)
                and _markdown_tables_complete(frontend_content)
            ),
            "deterministic_fallback_used": bool(
                done.get("deterministic_fallback_used")
            ),
        }
        failures = _evaluate_case(case, frontend_content, record)
        unsupported_claim_failures = {
            "forbidden_content_present",
            "unsupported_metric_value_asserted",
            "unsupported_metric_substitution",
        }
        semantic_failures = unsupported_claim_failures | {
            "expected_grounded_content_missing",
            "quantitative_table_missing",
            "single_document_cross_company_note",
        }
        record["unsupported_claims_detected"] = bool(
            unsupported_claim_failures.intersection(failures)
        )
        record["response_correctness"] = not bool(
            semantic_failures.intersection(failures)
        )
        record["passed"] = not failures
        record["failed_checks"] = failures
        return record
    finally:
        chat_routes.log_event = original_log_event
        chat_routes.stream_answer = original_stream_answer
        chat_routes.embed_text = original_embed_text
        chat_routes._recall_memory_context = original_recall
        chat_routes._store_memory_candidate = original_store
        clear_history(session_id, user_id)
        revoke_session(auth_token)


def _write_report(path: Path, record: dict, *, reset: bool) -> None:
    existing = {"case_count": 0, "passed_case_count": 0, "cases": []}
    if path.exists() and not reset:
        existing = json.loads(path.read_text(encoding="utf-8"))
    cases = [
        item for item in existing.get("cases", []) if item.get("case_id") != record["case_id"]
    ]
    cases.append(record)
    order = {case.case_id: index for index, case in enumerate(CASES)}
    cases.sort(key=lambda item: order.get(item.get("case_id"), len(order)))
    payload = {
        "mode": record["mode"],
        "case_count": len(cases),
        "passed_case_count": sum(bool(item.get("passed")) for item in cases),
        "complete_matrix": len(cases) == len(CASES),
        "contains_prompt_or_pdf_content": False,
        "cases": cases,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    output = args.output or Path(
        "reports/feature85_rag_qa_validation"
    ) / f"{args.mode}_matrix.json"
    record = run_case(
        CASE_BY_ID[args.case],
        mode=args.mode,
        owner_email=args.owner_email,
    )
    _write_report(output, record, reset=args.reset_report)
    print(
        json.dumps(
            {
                "case_id": record["case_id"],
                "passed": record["passed"],
                "intent": record["intent"],
                "route": record["route"],
                "scope": record["scope"],
                "provider_finish_reason": record["provider_finish_reason"],
                "response_complete": record["response_complete"],
                "failed_checks": record["failed_checks"],
            }
        )
    )
    return 0 if record["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
