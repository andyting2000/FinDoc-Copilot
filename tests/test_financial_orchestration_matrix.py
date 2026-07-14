from __future__ import annotations

from dataclasses import dataclass
import json

from fastapi.testclient import TestClient
import pytest

from app.core.config import settings
from app.main import app
from app.schemas.auth import UserIdentity
from app.services.auth_service import AuthContext, require_normal_user
from app.services.document_evidence_status import DocumentEvidenceStatusType
import app.api.routes.chat as chat_routes
import app.db.vector_store as vector_store
import app.services.financial_analysis as financial_analysis


OWNER_USER_ID = "feature85-orchestration-owner"
SHIELD_ID = "7cad6f3c-b262-5f3e-82ba-08aa0ce66f31"
FINE_ID = "cf1eeb39-6d4e-5678-97e3-b9af05deb7cf"
BEZLIFE_ID = "c3a39271-1d38-5eec-942f-96873818e763"

DOCUMENTS = [
    {"document_id": BEZLIFE_ID, "filename": "BEZLIFE MARKETING SDN BHD.pdf", "status": "indexed"},
    {"document_id": FINE_ID, "filename": "FINE BATIK SDN BHD.pdf", "status": "indexed"},
    {"document_id": "info-house", "filename": "AGENSI PEKERJAAN INFO HOUSE.pdf", "status": "indexed"},
    {"document_id": "jconnector", "filename": "AGENSI PEKERJAAN JCONNECTOR.pdf", "status": "indexed"},
    {"document_id": "rahsia", "filename": "RAHSIA HERBAL SDN BHD.pdf", "status": "indexed"},
    {"document_id": SHIELD_ID, "filename": "Shield-Plus.pdf", "status": "indexed"},
]


def _table_chunk(
    chunk_index: int,
    page_number: int,
    rows: tuple[tuple[str, str, str], ...],
) -> dict:
    lines = ["Header: 2024 | 2023"]
    for label, current, comparative in rows:
        lines.extend((f"Metric: {label}", f"Values: {current} | {comparative}"))
    return {
        "chunk_index": chunk_index,
        "page_number": page_number,
        "source_type": "table",
        "table_index": 1,
        "section_heading": "Statement of Financial Position",
        "content": "\n".join(lines),
    }


CHUNKS_BY_DOCUMENT = {
    BEZLIFE_ID: [
        {
            "chunk_index": 60,
            "page_number": 13,
            "source_type": "table",
            "table_index": 4,
            "section_heading": "Statement of Financial Position as at 31 December 2024",
            "content": "\n".join(
                [
                    "Header: NOTES | 2024 RM | COMPARATIVE RM",
                    "Metric: TOTAL ASSETS",
                    "Values: 214,624 | 300",
                    "Metric: Total current liabilities",
                    "Values: 114,071 | 3,297",
                    "Metric: Other payables and accruals",
                    "Values: 5 | 63,381 | 1,398",
                ]
            ),
        },
        {
            "chunk_index": 67,
            "page_number": 14,
            "source_type": "table",
            "table_index": 5,
            "section_heading": "Statement of Comprehensive Income for the year ended 31 December 2024",
            "content": "\n".join(
                [
                    "Header: NOTES | 2024 RM",
                    "Metric: Turnover",
                    "Values: 7 | 884,596",
                    "Metric: Profit / (Loss) before taxation",
                    "Values: 8 | 128,242 | (3,097)",
                ]
            ),
        },
    ],
    FINE_ID: [
        _table_chunk(
            68,
            14,
            (
                ("Turnover", "6,715", "56,984"),
                ("Loss before taxation", "(23,562)", "(77,641)"),
                ("TOTAL ASSETS", "1,173,984", "1,252,006"),
                ("Current liabilities", "850,000", "790,000"),
                ("Total liabilities", "900,000", "830,000"),
                ("Total equity", "273,984", "422,006"),
                ("Cash and bank balances", "40,000", "52,000"),
                ("Other payables and accruals", "109,307", "100,076"),
            ),
        )
    ],
    "info-house": [
        _table_chunk(
            66,
            13,
            (
                ("Revenue", "120,000", "100,000"),
                ("Profit before tax", "8,000", "7,000"),
                ("TOTAL ASSETS", "500,000", "470,000"),
            ),
        )
    ],
    "jconnector": [
        _table_chunk(
            67,
            13,
            (
                ("Loss before tax", "(2,000)", "(4,000)"),
                ("TOTAL ASSETS", "300,000", "290,000"),
                ("Current liabilities", "90,000", "100,000"),
            ),
        )
    ],
    "rahsia": [
        _table_chunk(
            69,
            15,
            (
                ("Revenue", "220,000", "210,000"),
                ("Loss before tax", "(10,000)", "(8,000)"),
                ("TOTAL ASSETS", "650,000", "620,000"),
            ),
        )
    ],
    SHIELD_ID: [
        _table_chunk(
            36,
            8,
            (
                ("Revenue", "25,258", "26,933"),
                ("Loss before tax", "(13,171)", "(11,514)"),
                ("Current liabilities", "48,000", "42,000"),
                ("Other payable", "10,000", "8,000"),
                ("Amount due to director", "20,000", "18,000"),
            ),
        )
    ],
}

FINE_NOTE_RECORD = {
    "id": 7527,
    "filename": "FINE BATIK SDN BHD.pdf",
    "document_id": FINE_ID,
    "owner_user_id": OWNER_USER_ID,
    "chunk_index": 113,
    "page_number": 22,
    "char_start": 100,
    "char_end": 280,
    "source_type": "table",
    "table_index": 11,
    "section_heading": "Trade and other payables",
    "content": (
        "Other payables and accruals | 2024 | 2023\n"
        "Other payables | 42,307 | 38,076\n"
        "Accruals | 67,000 | 62,000"
    ),
}


@dataclass(frozen=True)
class MatrixCase:
    case_id: str
    question: str
    intent: str
    route: str
    scope: str
    selected_document_ids: tuple[str, ...]
    response_contains: tuple[str, ...] = ()
    response_excludes: tuple[str, ...] = ()
    final_chunk_ids: tuple[str, ...] = ()
    available_metrics: tuple[str, ...] = ()
    unavailable_metrics: tuple[str, ...] = ()
    deterministic_analysis: bool = False
    generic_retrieval: bool = False
    unsupported_guard: bool = False
    available_document_ids: tuple[str, ...] = ()


ALL_DOCUMENT_IDS = tuple(document["document_id"] for document in DOCUMENTS)
MATRIX_CASES = (
    MatrixCase(
        "one_document_broad_analysis",
        (
            "Compare the company's 2024 and 2023 financial performance using revenue, "
            "profit or loss before tax, total assets and major liabilities. Highlight the "
            "most important changes."
        ),
        "single_doc_analysis",
        "deterministic_financial_analysis",
        "single_document",
        (BEZLIFE_ID,),
        ("884,596", "128,242", "Unavailable requested metrics: total liabilities"),
        response_excludes=("Cross-company note",),
        final_chunk_ids=(f"{BEZLIFE_ID}:60", f"{BEZLIFE_ID}:67"),
        deterministic_analysis=True,
        available_document_ids=(BEZLIFE_ID,),
    ),
    MatrixCase(
        "shield_direct_revenue",
        "What was Shield Plus revenue in 2024?",
        "exact_metric",
        "deterministic_financial_analysis",
        "single_document",
        (SHIELD_ID,),
        ("25,258", "revenue"),
        response_excludes=("Cross-company note",),
        final_chunk_ids=(f"{SHIELD_ID}:36",),
        available_metrics=("revenue",),
        deterministic_analysis=True,
    ),
    MatrixCase(
        "shield_comparative_pbt",
        "How did Shield-Plus profit before tax change from 2023 to 2024?",
        "comparative_metric",
        "deterministic_financial_analysis",
        "single_document",
        (SHIELD_ID,),
        ("-13,171", "loss increased"),
        response_excludes=("Cross-company note",),
        final_chunk_ids=(f"{SHIELD_ID}:36",),
        available_metrics=("profit before tax",),
        deterministic_analysis=True,
    ),
    MatrixCase(
        "sole_document_main_liabilities",
        (
            "What are the company's main liabilities in 2024, and how did the major "
            "liability items change compared with 2023?"
        ),
        "single_doc_analysis",
        "deterministic_financial_analysis",
        "single_document",
        (SHIELD_ID,),
        (
            "current liabilities",
            "trade and other payables",
            "amount due to director",
            "Unavailable requested metrics: total liabilities",
        ),
        response_excludes=("Cross-company note", "no liability information"),
        final_chunk_ids=(f"{SHIELD_ID}:36",),
        available_metrics=(
            "current liabilities",
            "trade and other payables",
            "amount due to director",
        ),
        unavailable_metrics=(
            "total liabilities",
            "non-current liabilities",
            "borrowings",
        ),
        deterministic_analysis=True,
        available_document_ids=(SHIELD_ID,),
    ),
    MatrixCase(
        "shield_liquidity_profitability",
        "Assess Shield-Plus liquidity and profitability between 2023 and 2024.",
        "single_doc_analysis",
        "deterministic_financial_analysis",
        "single_document",
        (SHIELD_ID,),
        ("revenue", "current liabilities", "cash and bank balances"),
        response_excludes=("Cross-company note",),
        final_chunk_ids=(f"{SHIELD_ID}:36",),
        available_metrics=("revenue", "profit before tax", "current liabilities"),
        unavailable_metrics=("cash and bank balances", "current assets"),
        deterministic_analysis=True,
    ),
    MatrixCase(
        "shield_assets_equity_liabilities",
        "Summarize the company's total assets, equity and major liabilities for 2024 and 2023.",
        "single_doc_analysis",
        "deterministic_financial_analysis",
        "single_document",
        (SHIELD_ID,),
        (
            "current liabilities",
            "trade and other payables",
            "amount due to director",
            "Unavailable requested metrics: total assets",
        ),
        response_excludes=("Cross-company note",),
        final_chunk_ids=(f"{SHIELD_ID}:36",),
        available_metrics=(
            "current liabilities",
            "trade and other payables",
            "amount due to director",
        ),
        deterministic_analysis=True,
        available_document_ids=(SHIELD_ID,),
    ),
    MatrixCase(
        "fine_batik_other_payables",
        "What are Fine Batik's other payables made up of?",
        "note_explanation",
        "note_table_retrieval",
        "single_document",
        (FINE_ID,),
        final_chunk_ids=("7527",),
        generic_retrieval=True,
    ),
    MatrixCase(
        "multi_metric_comparison",
        (
            "Compare the uploaded companies using revenue, profit or loss before tax, "
            "total assets and major liabilities. Clearly separate the results by company "
            "and reporting period."
        ),
        "multi_doc_comparison",
        "deterministic_financial_analysis",
        "multi_document",
        ALL_DOCUMENT_IDS,
        ("Shield-Plus.pdf", "FINE BATIK SDN BHD.pdf"),
        deterministic_analysis=True,
    ),
    MatrixCase(
        "multi_strengths_risks",
        (
            "Compare the uploaded companies' financial strengths and risks using liquidity, "
            "profitability, asset position and major liabilities. Distinguish clearly between "
            "document facts and interpretation."
        ),
        "multi_doc_comparison",
        "deterministic_financial_analysis",
        "multi_document",
        ALL_DOCUMENT_IDS,
        ("Document facts", "Interpretation"),
        deterministic_analysis=True,
    ),
    MatrixCase(
        "unsupported_ebitda",
        "What was EBITDA in 2024?",
        "unsupported_metric",
        "unsupported_metric_guard",
        "ambiguous",
        ALL_DOCUMENT_IDS,
        ("could not find a reported EBITDA",),
        unsupported_guard=True,
    ),
    MatrixCase(
        "bezlife_metric_clarification",
        "What was BEZLIFE in 2024?",
        "metric_clarification",
        "metric_clarification",
        "single_document",
        (BEZLIFE_ID,),
        ("which financial metric",),
    ),
)


@pytest.fixture
def orchestration_runner(monkeypatch):
    events = []
    generations = []
    embedding_calls = []
    active_documents = list(DOCUMENTS)

    def fake_list_documents(owner_user_id):
        assert owner_user_id == OWNER_USER_ID
        return active_documents

    monkeypatch.setattr(chat_routes, "list_documents", fake_list_documents)
    monkeypatch.setattr(chat_routes, "get_extraction", lambda *_args: None)
    monkeypatch.setattr(
        financial_analysis,
        "get_chunk_records_by_document",
        lambda document_id, owner_user_id: (
            CHUNKS_BY_DOCUMENT[document_id]
            if owner_user_id == OWNER_USER_ID
            else []
        ),
    )

    def fake_embed(query):
        embedding_calls.append(query)
        return [0.01] * settings.EMBEDDING_DIMENSION

    monkeypatch.setattr(chat_routes, "embed_text", fake_embed)

    vector_record = dict(FINE_NOTE_RECORD)
    vector_record.update(
        {"vector_distance": 0.1, "vector_score": 0.91, "vector_rank": 1}
    )
    keyword_record = dict(FINE_NOTE_RECORD)
    keyword_record.update({"keyword_score": 8.0, "keyword_rank": 1})
    monkeypatch.setattr(
        vector_store,
        "search_vector_chunk_records",
        lambda **kwargs: [dict(vector_record)]
        if kwargs.get("document_id") == FINE_ID
        else [],
    )
    monkeypatch.setattr(
        vector_store,
        "search_keyword_chunk_records",
        lambda **kwargs: [dict(keyword_record)]
        if kwargs.get("document_id") == FINE_ID
        else [],
    )
    monkeypatch.setattr(chat_routes, "_recall_memory_context", lambda *_args: [])
    monkeypatch.setattr(chat_routes, "_store_memory_candidate", lambda *_args: None)
    monkeypatch.setattr(
        chat_routes,
        "log_event",
        lambda _logger, event, *args, **fields: events.append((event, fields)),
    )

    def fake_stream(
        context_chunks,
        question,
        _history,
        memory_context=None,
        context_status="strong",
        financial_metadata=None,
        document_evidence_status=None,
    ):
        generations.append(
            {
                "question": question,
                "context_chunks": context_chunks,
                "context_status": context_status,
                "document_evidence_status": document_evidence_status,
            }
        )
        if document_evidence_status is not None:
            if (
                document_evidence_status.status
                == DocumentEvidenceStatusType.METRIC_CLARIFICATION_NEEDED
            ):
                yield "Which financial metric would you like for 2024?"
            else:
                yield "I searched the uploaded document context but could not find a reported EBITDA figure for 2024."
            return
        if "strengths and risks" in question:
            yield "Document facts are shown above. Interpretation remains cautious and coverage-aware."
            return
        if "made up of" in question:
            yield "The retrieved note provides a breakdown into other payables and accruals."
            return
        yield "Controlled grounded narrative."

    monkeypatch.setattr(chat_routes, "stream_answer", fake_stream)
    monkeypatch.setattr(
        chat_routes,
        "format_analysis_markdown_tables",
        financial_analysis.format_analysis_markdown_tables,
    )
    app.dependency_overrides[require_normal_user] = lambda: AuthContext(
        token="feature85-token",
        user=UserIdentity(
            user_id=OWNER_USER_ID,
            email="feature85@example.com",
            display_name="Feature 85",
            is_admin=False,
            account_type="user",
        ),
    )

    def run(case: MatrixCase):
        active_documents[:] = [
            document
            for document in DOCUMENTS
            if not case.available_document_ids
            or document["document_id"] in case.available_document_ids
        ]
        events.clear()
        generations.clear()
        embedding_calls.clear()
        client = TestClient(app)
        try:
            response = client.post(
                "/api/chat/stream",
                json={"question": case.question, "use_user_documents": True},
            )
        finally:
            client.close()
        orchestration = next(
            fields
            for event, fields in events
            if event == "chat.orchestration_resolved"
        )
        final_context = next(
            fields
            for event, fields in events
            if event == "chat.final_prompt_context"
        )
        return response, orchestration, final_context, list(generations), list(embedding_calls)

    yield run
    app.dependency_overrides.pop(require_normal_user, None)


@pytest.mark.parametrize("case", MATRIX_CASES, ids=lambda case: case.case_id)
def test_local_financial_product_matrix(case, orchestration_runner):
    response, orchestration, final_context, generations, embedding_calls = (
        orchestration_runner(case)
    )

    assert response.status_code == 200
    payloads = [
        json.loads(block[6:])
        for block in response.text.split("\n\n")
        if block.startswith("data: {")
    ]
    done = [payload for payload in payloads if payload.get("type") == "done"]
    assert len(done) == 1
    assert done[0]["completion_status"] == "completed"
    assert not any(payload.get("type") == "error" for payload in payloads)
    streamed_content = "".join(
        payload.get("content", "")
        for payload in payloads
        if payload.get("type") == "token"
    )
    assert done[0]["content"] == streamed_content
    assert not chat_routes._has_incomplete_markdown(done[0]["content"])
    assert orchestration["intent"] == case.intent
    assert orchestration["route"] == case.route
    assert orchestration["scope"] == case.scope
    assert orchestration["fallback_reason"] is None
    assert tuple(orchestration["resolved_document_ids"]) == case.selected_document_ids
    assert orchestration["resolved_document_count"] == len(case.selected_document_ids)
    assert orchestration["deterministic_analysis_called"] is case.deterministic_analysis
    assert orchestration["generic_retrieval_called"] is case.generic_retrieval
    assert orchestration["unsupported_guard_called"] is case.unsupported_guard
    assert orchestration["generation_called"] is True
    assert not ({"content", "prompt", "financial_values", "embedding"} & orchestration.keys())

    for metric in case.available_metrics:
        assert any(
            metric in metrics
            for metrics in orchestration["available_requested_metrics_by_document"].values()
        )
    for metric in case.unavailable_metrics:
        assert any(
            metric in metrics
            for metrics in orchestration["unavailable_requested_metrics_by_document"].values()
        )

    if case.final_chunk_ids:
        assert tuple(final_context["chunk_ids"]) == case.final_chunk_ids
    if case.deterministic_analysis:
        assert final_context["chunk_ids"]
        assert not embedding_calls
    if case.generic_retrieval:
        assert embedding_calls
        assert final_context["evidence_metadata"][0]["source_type"] == "table"
    if case.unsupported_guard or case.intent == "metric_clarification":
        assert not final_context["chunk_ids"]
        assert not embedding_calls
        assert generations[0]["document_evidence_status"] is not None

    for expected in case.response_contains:
        assert expected.casefold() in response.text.casefold()
    for forbidden in case.response_excludes:
        assert forbidden.casefold() not in response.text.casefold()


def _matrix_case(case_id: str) -> MatrixCase:
    return next(case for case in MATRIX_CASES if case.case_id == case_id)


def _completed_content(response) -> str:
    payloads = [
        json.loads(block[6:])
        for block in response.text.split("\n\n")
        if block.startswith("data: {")
    ]
    return next(payload["content"] for payload in payloads if payload.get("type") == "done")


def test_implicit_sole_document_scope_is_resolved_before_analysis(orchestration_runner):
    response, orchestration, _context, _generations, _embeddings = orchestration_runner(
        _matrix_case("sole_document_main_liabilities")
    )

    assert response.status_code == 200
    assert orchestration["scope_source"] == "implicit_sole_document"
    assert orchestration["resolved_document_ids"] == [SHIELD_ID]


def test_partial_liability_coverage_keeps_supported_metrics(orchestration_runner):
    response, orchestration, _context, _generations, _embeddings = orchestration_runner(
        _matrix_case("sole_document_main_liabilities")
    )
    content = _completed_content(response)

    assert "current liabilities" in content
    assert "amount due to director" in content
    assert "Unavailable requested metrics" in content
    assert orchestration["fallback_reason"] is None


def test_single_document_output_prefers_filename_and_has_no_cross_company_note(
    orchestration_runner,
):
    response, _orchestration, _context, _generations, _embeddings = orchestration_runner(
        _matrix_case("sole_document_main_liabilities")
    )
    content = _completed_content(response)

    assert "### Shield-Plus.pdf" in content
    assert "Cross-company note" not in content


def test_multi_document_partial_coverage_is_reported_per_company(orchestration_runner):
    response, orchestration, _context, _generations, _embeddings = orchestration_runner(
        _matrix_case("multi_metric_comparison")
    )

    assert response.status_code == 200
    assert len(orchestration["available_requested_metrics_by_document"]) == 6
    assert len(orchestration["unavailable_requested_metrics_by_document"]) == 6
    assert any(orchestration["unavailable_requested_metrics_by_document"].values())


def test_supported_analytical_routes_never_call_generic_rag(orchestration_runner):
    for case_id in (
        "shield_direct_revenue",
        "shield_comparative_pbt",
        "sole_document_main_liabilities",
        "one_document_broad_analysis",
        "shield_liquidity_profitability",
        "shield_assets_equity_liabilities",
        "multi_metric_comparison",
        "multi_strengths_risks",
    ):
        response, orchestration, _context, _generations, embedding_calls = (
            orchestration_runner(_matrix_case(case_id))
        )
        assert response.status_code == 200
        assert orchestration["route"] == "deterministic_financial_analysis"
        assert orchestration["generic_retrieval_called"] is False
        assert embedding_calls == []
