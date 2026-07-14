from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Callable, Iterable

from app.services.retrieval_validation import (
    RetrievalValidationResult,
    validate_retrieval,
)


QUERY_REPAIR_VERSION = "financial_query_repair_v1"
MAX_CORRECTIVE_RETRIES = 1
CORRECTIVE_STRATEGY_LABEL = "corrective_hybrid_v2"

UNSUPPORTED_METRIC_RE = re.compile(r"\bebitda\b|\bebit\b", re.IGNORECASE)
YEAR_RE = re.compile(r"\b20\d{2}\b")


@dataclass(frozen=True)
class QueryRepairResult:
    original_query: str
    repaired_query: str
    repair_applied: bool
    repair_reason: str
    detected_intent: tuple[str, ...] = ()
    expansion_terms: tuple[str, ...] = ()
    repair_fingerprint: str = ""


@dataclass(frozen=True)
class CorrectiveRetrievalDiagnostics:
    correction_triggered: bool
    correction_reason: str
    original_query: str
    repaired_query: str | None
    detected_intent: tuple[str, ...]
    expansion_terms: tuple[str, ...]
    initial_validation_reason: str
    final_validation_reason: str
    initial_result_count: int
    corrective_result_count: int
    merged_result_count: int
    final_status: str
    retry_count: int
    initial_assessment_level: str = ""
    final_assessment_level: str = ""
    should_answer: bool = False
    should_retry: bool = False
    should_abstain: bool = True
    fallback_to_initial: bool = False
    final_evidence_count: int = 0


@dataclass(frozen=True)
class CorrectiveRetrievalResult:
    results: list[dict]
    initial_results: list[dict]
    corrective_results: list[dict]
    initial_validation: RetrievalValidationResult
    final_validation: RetrievalValidationResult
    repair: QueryRepairResult
    diagnostics: CorrectiveRetrievalDiagnostics


SearchFunction = Callable[..., list[dict]]
EmbeddingFunction = Callable[[str], list[float]]


def repair_financial_query(query: str) -> QueryRepairResult:
    original_query = query.strip()
    normalized = _normalize(query)
    intents: list[str] = []
    expansion_terms: list[str] = []
    reasons: list[str] = []

    if not original_query:
        return _repair_result(query, original_query, False, "empty_query", (), ())
    if UNSUPPORTED_METRIC_RE.search(original_query):
        return _repair_result(
            query,
            original_query,
            False,
            "unsupported_metric_no_repair",
            ("unsupported_metric",),
            (),
        )

    if _contains_any(normalized, ("sales", "revenue", "turnover")):
        intents.append("terminology_mismatch")
        reasons.append("revenue_sales_turnover_alias")
        expansion_terms.extend(("revenue", "turnover", "sales"))

    if re.search(r"\b(profit|loss)\s+before\s+(tax|taxation)\b", normalized) or re.search(
        r"\bpbt\b", normalized
    ):
        intents.extend(("terminology_mismatch", "profit_loss"))
        reasons.append("profit_before_tax_alias")
        expansion_terms.extend(
            (
                "profit before taxation",
                "loss before taxation",
                "profit before tax",
                "PBT",
                "statement of comprehensive income",
                "statement of profit or loss",
            )
        )

    if re.search(r"\b(profit|loss)\s+after\s+(tax|taxation)\b", normalized) or re.search(
        r"\bpat\b", normalized
    ):
        intents.extend(("terminology_mismatch", "profit_loss"))
        reasons.append("profit_after_tax_alias")
        expansion_terms.extend(
            (
                "profit after taxation",
                "loss after taxation",
                "profit after tax",
                "PAT",
                "statement of comprehensive income",
                "statement of profit or loss",
            )
        )

    if re.search(r"\bcash\b|\bbank balances?\b", normalized):
        intents.append("cash_balance")
        reasons.append("cash_bank_balance_alias")
        expansion_terms.extend(("cash and bank balances", "bank balances", "cash"))

    if re.search(r"\bdirectors?\b", normalized):
        intents.append("director_balance")
        reasons.append("director_balance_alias")
        expansion_terms.extend(
            (
                "amount due to director",
                "amount due to directors",
                "owed to director",
                "director balance",
            )
        )

    if re.search(r"\b(accumulated|retained)\s+(losses|earnings|profits?)\b", normalized):
        intents.append("retained_result")
        reasons.append("retained_result_alias")
        expansion_terms.extend(
            (
                "accumulated losses",
                "retained losses",
                "retained earnings",
                "statement of financial position",
            )
        )

    if re.search(r"\b(other payables?|payables?|accruals?)\b", normalized):
        intents.append("note_table")
        reasons.append("payable_accrual_note_intent")
        expansion_terms.extend(
            (
                "notes to the financial statements",
                "note",
                "table",
                "breakdown",
                "composition",
                "trade and other payables",
            )
        )

    if re.search(r"\b(breakdown|made up of|composition|note|notes|table)\b", normalized):
        intents.append("note_table")
        reasons.append("explicit_note_table_intent")
        expansion_terms.extend(
            (
                "notes to the financial statements",
                "table",
                "breakdown",
                "composition",
            )
        )

    if re.search(
        r"\b(statement of financial position|balance sheet|financial position|total assets?|total liabilities|equity)\b",
        normalized,
    ):
        intents.append("statement_intent")
        reasons.append("financial_position_statement_hint")
        expansion_terms.extend(
            (
                "statement of financial position",
                "balance sheet",
                "assets",
                "liabilities",
                "equity",
            )
        )

    if re.search(
        r"\b(statement of comprehensive income|profit or loss|income statement|gross profit|cost of sales)\b",
        normalized,
    ):
        intents.append("statement_intent")
        reasons.append("profit_loss_statement_hint")
        expansion_terms.extend(
            (
                "statement of comprehensive income",
                "statement of profit or loss",
                "turnover",
                "cost of sales",
                "gross profit",
            )
        )

    if _has_comparative_intent(normalized):
        intents.append("comparative_year")
        reasons.append("comparative_year_preserved")
        expansion_terms.extend(("comparative", "current year", "previous year"))
        expansion_terms.extend(YEAR_RE.findall(original_query))

    deduped_terms = _dedupe_terms(expansion_terms, original_query)
    deduped_intents = tuple(_dedupe_values(intents))
    if not deduped_terms:
        return _repair_result(
            query,
            original_query,
            False,
            "no_deterministic_repair_available",
            deduped_intents,
            (),
        )

    repaired_query = f"{original_query} {' '.join(deduped_terms)}"
    return _repair_result(
        query,
        repaired_query,
        True,
        "+".join(_dedupe_values(reasons)) or "deterministic_expansion",
        deduped_intents,
        tuple(deduped_terms),
    )


def retrieve_with_correction(
    *,
    query: str,
    query_embedding: list[float],
    search_fn: SearchFunction,
    embed_fn: EmbeddingFunction,
    filename: str = "",
    top_k: int = 5,
    owner_user_id: str | None = None,
    document_id: str | None = None,
    fallback_to_initial_on_correction_error: bool = False,
) -> CorrectiveRetrievalResult:
    initial_results = search_fn(
        query=query,
        query_embedding=query_embedding,
        filename=filename,
        top_k=top_k,
        owner_user_id=owner_user_id,
        document_id=document_id,
    )
    initial_validation = validate_retrieval(query, initial_results)
    repair = repair_financial_query(query)
    should_retry, correction_reason = should_trigger_correction(
        validation=initial_validation,
        repair=repair,
    )

    if not should_retry:
        final_status = "initial_sufficient" if initial_validation.should_answer else "insufficient_after_correction"
        diagnostics = CorrectiveRetrievalDiagnostics(
            correction_triggered=False,
            correction_reason=correction_reason,
            original_query=query,
            repaired_query=None,
            detected_intent=repair.detected_intent,
            expansion_terms=repair.expansion_terms,
            initial_validation_reason=initial_validation.reason,
            final_validation_reason=initial_validation.reason,
            initial_result_count=len(initial_results),
            corrective_result_count=0,
            merged_result_count=len(initial_results),
            final_status=final_status,
            retry_count=0,
            initial_assessment_level=initial_validation.evidence_level,
            final_assessment_level=initial_validation.evidence_level,
            should_answer=initial_validation.should_answer,
            should_retry=initial_validation.should_retry,
            should_abstain=initial_validation.should_abstain,
            final_evidence_count=len(initial_results),
        )
        return CorrectiveRetrievalResult(
            results=_tag_results(initial_results, "initial"),
            initial_results=initial_results,
            corrective_results=[],
            initial_validation=initial_validation,
            final_validation=initial_validation,
            repair=repair,
            diagnostics=diagnostics,
        )

    try:
        corrective_embedding = embed_fn(repair.repaired_query)
        if corrective_embedding is None:
            raise RuntimeError("corrective_embedding_failed")
        corrective_results = search_fn(
            query=repair.repaired_query,
            query_embedding=corrective_embedding,
            filename=filename,
            top_k=top_k,
            owner_user_id=owner_user_id,
            document_id=document_id,
        )
    except Exception as exc:
        if not fallback_to_initial_on_correction_error:
            raise
        tagged_initial_results = _tag_results(initial_results, "initial")
        diagnostics = CorrectiveRetrievalDiagnostics(
            correction_triggered=True,
            correction_reason=f"{correction_reason}; corrective_retry_failed:{exc.__class__.__name__}",
            original_query=query,
            repaired_query=repair.repaired_query,
            detected_intent=repair.detected_intent,
            expansion_terms=repair.expansion_terms,
            initial_validation_reason=initial_validation.reason,
            final_validation_reason=initial_validation.reason,
            initial_result_count=len(initial_results),
            corrective_result_count=0,
            merged_result_count=len(tagged_initial_results),
            final_status=(
                "initial_sufficient"
                if initial_validation.should_answer
                else "initial_returned_after_correction_failure"
            ),
            retry_count=MAX_CORRECTIVE_RETRIES,
            initial_assessment_level=initial_validation.evidence_level,
            final_assessment_level=initial_validation.evidence_level,
            should_answer=initial_validation.should_answer,
            should_retry=False,
            should_abstain=not initial_validation.should_answer,
            fallback_to_initial=True,
            final_evidence_count=len(tagged_initial_results),
        )
        return CorrectiveRetrievalResult(
            results=tagged_initial_results,
            initial_results=initial_results,
            corrective_results=[],
            initial_validation=initial_validation,
            final_validation=initial_validation,
            repair=repair,
            diagnostics=diagnostics,
        )
    merged_results = merge_retrieval_results(
        initial_results,
        corrective_results,
        top_k=top_k,
    )
    final_validation = validate_retrieval(query, merged_results)
    final_status = (
        "corrected_sufficient"
        if final_validation.should_answer
        else "insufficient_after_correction"
    )
    diagnostics = CorrectiveRetrievalDiagnostics(
        correction_triggered=True,
        correction_reason=correction_reason,
        original_query=query,
        repaired_query=repair.repaired_query,
        detected_intent=repair.detected_intent,
        expansion_terms=repair.expansion_terms,
        initial_validation_reason=initial_validation.reason,
        final_validation_reason=final_validation.reason,
        initial_result_count=len(initial_results),
        corrective_result_count=len(corrective_results),
        merged_result_count=len(merged_results),
        final_status=final_status,
        retry_count=MAX_CORRECTIVE_RETRIES,
        initial_assessment_level=initial_validation.evidence_level,
        final_assessment_level=final_validation.evidence_level,
        should_answer=final_validation.should_answer,
        should_retry=False,
        should_abstain=final_validation.should_abstain,
        final_evidence_count=len(merged_results),
    )
    return CorrectiveRetrievalResult(
        results=merged_results,
        initial_results=initial_results,
        corrective_results=corrective_results,
        initial_validation=initial_validation,
        final_validation=final_validation,
        repair=repair,
        diagnostics=diagnostics,
    )


def should_trigger_correction(
    *,
    validation: RetrievalValidationResult,
    repair: QueryRepairResult,
) -> tuple[bool, str]:
    if validation.should_answer and not validation.should_retry:
        return False, "initial_validation_sufficient"
    if not validation.should_retry:
        return False, validation.reason
    if not repair.repair_applied:
        return False, repair.repair_reason
    return True, validation.reason


def merge_retrieval_results(
    initial_results: list[dict],
    corrective_results: list[dict],
    *,
    top_k: int,
) -> list[dict]:
    merged: dict[str, dict] = {}
    for rank, result in enumerate(initial_results, start=1):
        identity = _chunk_identity(result)
        item = dict(result)
        item["initial_rank"] = rank
        item["retrieval_pass"] = "initial"
        item["retrieval_passes"] = ["initial"]
        merged[identity] = item

    for rank, result in enumerate(corrective_results, start=1):
        identity = _chunk_identity(result)
        if identity not in merged:
            item = dict(result)
            item["corrective_rank"] = rank
            item["retrieval_pass"] = "corrective"
            item["retrieval_passes"] = ["corrective"]
            merged[identity] = item
            continue

        existing = merged[identity]
        existing["corrective_rank"] = rank
        existing["retrieval_pass"] = "both"
        existing["retrieval_passes"] = ["initial", "corrective"]
        for key in (
            "hybrid_score",
            "vector_score",
            "keyword_score",
            "content_signal_score",
        ):
            if result.get(key) is not None:
                existing[key] = max(float(existing.get(key) or 0), float(result[key]))
        if existing.get("vector_rank") is None and result.get("vector_rank") is not None:
            existing["vector_rank"] = result["vector_rank"]
        if existing.get("keyword_rank") is None and result.get("keyword_rank") is not None:
            existing["keyword_rank"] = result["keyword_rank"]

    ranked = sorted(
        merged.values(),
        key=lambda result: (
            -_corrective_fusion_score(result),
            result.get("initial_rank") or 10**9,
            result.get("corrective_rank") or 10**9,
            str(result.get("filename") or ""),
            int(result.get("chunk_index") or 0),
            str(result.get("id") or ""),
        ),
    )
    for result in ranked:
        result["corrective_fusion_score"] = _corrective_fusion_score(result)
    return ranked[:top_k]


def corrective_regression_trace(result: CorrectiveRetrievalResult) -> dict:
    """Build a content-free trace for comparing baseline and corrective paths."""
    return {
        "baseline_like_path": {
            "bm25_ranked_count": _ranked_count(result.initial_results, "keyword_rank"),
            "vector_ranked_count": _ranked_count(result.initial_results, "vector_rank"),
            "rrf_result_count": len(result.initial_results),
            "top_chunk_ids": _top_chunk_ids(result.initial_results),
            "validation_status": result.initial_validation.is_sufficient,
            "validation_reason": result.initial_validation.reason,
            "assessment_level": result.initial_validation.evidence_level,
            "should_answer": result.initial_validation.should_answer,
            "should_retry": result.initial_validation.should_retry,
            "should_abstain": result.initial_validation.should_abstain,
        },
        "corrective_production_path": {
            "initial_bm25_ranked_count": _ranked_count(result.initial_results, "keyword_rank"),
            "initial_vector_ranked_count": _ranked_count(result.initial_results, "vector_rank"),
            "initial_rrf_result_count": len(result.initial_results),
            "initial_validation_status": result.initial_validation.is_sufficient,
            "initial_validation_reason": result.initial_validation.reason,
            "initial_assessment_level": result.initial_validation.evidence_level,
            "correction_triggered": result.diagnostics.correction_triggered,
            "correction_reason": result.diagnostics.correction_reason,
            "corrective_bm25_ranked_count": _ranked_count(result.corrective_results, "keyword_rank"),
            "corrective_vector_ranked_count": _ranked_count(result.corrective_results, "vector_rank"),
            "corrective_rrf_result_count": len(result.corrective_results),
            "merged_count": len(result.results),
            "final_validation_status": result.final_validation.is_sufficient,
            "final_validation_reason": result.final_validation.reason,
            "final_assessment_level": result.final_validation.evidence_level,
            "should_answer": result.final_validation.should_answer,
            "should_retry": result.final_validation.should_retry,
            "should_abstain": result.final_validation.should_abstain,
            "fallback_to_initial": result.diagnostics.fallback_to_initial,
            "final_evidence_count": len(result.results),
            "top_chunk_ids": _top_chunk_ids(result.results),
        },
    }


def _tag_results(results: list[dict], retrieval_pass: str) -> list[dict]:
    tagged = []
    for rank, result in enumerate(results, start=1):
        item = dict(result)
        item["retrieval_pass"] = retrieval_pass
        item["retrieval_passes"] = [retrieval_pass]
        if retrieval_pass == "initial":
            item["initial_rank"] = rank
        else:
            item["corrective_rank"] = rank
        tagged.append(item)
    return tagged


def _ranked_count(results: list[dict], rank_key: str) -> int:
    return sum(1 for result in results if result.get(rank_key) is not None)


def _top_chunk_ids(results: list[dict]) -> list[str]:
    return [_chunk_identity(result) for result in results]


def _corrective_fusion_score(result: dict) -> float:
    hybrid_score = float(result.get("hybrid_score") or 0)
    initial_rank = result.get("initial_rank")
    corrective_rank = result.get("corrective_rank")
    pass_score = 0.0
    if initial_rank:
        pass_score += 1 / (60 + int(initial_rank))
    if corrective_rank:
        pass_score += 1 / (60 + int(corrective_rank))
    return hybrid_score + pass_score


def _chunk_identity(result: dict) -> str:
    if result.get("id") is not None:
        return f"id:{result['id']}"
    if result.get("document_id") and result.get("chunk_index") is not None:
        return f"document:{result['document_id']}:{result['chunk_index']}"
    if result.get("filename") and result.get("chunk_index") is not None:
        return f"filename:{result['filename']}:{result['chunk_index']}"
    digest = hashlib.sha256(str(result.get("content") or "").encode("utf-8")).hexdigest()
    return f"content:{digest}"


def query_repair_fingerprint(repair: QueryRepairResult | None = None) -> str:
    payload: dict[str, object] = {"version": QUERY_REPAIR_VERSION}
    if repair is not None:
        payload.update(
            {
                "original_query": repair.original_query,
                "repaired_query": repair.repaired_query,
                "repair_reason": repair.repair_reason,
                "detected_intent": list(repair.detected_intent),
                "expansion_terms": list(repair.expansion_terms),
            }
        )
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _repair_result(
    original_query: str,
    repaired_query: str,
    repair_applied: bool,
    repair_reason: str,
    detected_intent: Iterable[str],
    expansion_terms: Iterable[str],
) -> QueryRepairResult:
    result = QueryRepairResult(
        original_query=original_query,
        repaired_query=repaired_query,
        repair_applied=repair_applied,
        repair_reason=repair_reason,
        detected_intent=tuple(detected_intent),
        expansion_terms=tuple(expansion_terms),
    )
    return QueryRepairResult(
        **{
            **result.__dict__,
            "repair_fingerprint": query_repair_fingerprint(result),
        }
    )


def _dedupe_terms(values: list[str], query: str) -> list[str]:
    query_normalized = _normalize(query)
    deduped = []
    seen = set()
    for value in values:
        normalized = _normalize(value)
        if not normalized or normalized in seen or normalized in query_normalized:
            continue
        seen.add(normalized)
        deduped.append(value)
    return deduped


def _dedupe_values(values: Iterable[str]) -> list[str]:
    deduped = []
    seen = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        deduped.append(value)
    return deduped


def _contains_any(text: str, values: Iterable[str]) -> bool:
    return any(re.search(rf"\b{re.escape(value)}\b", text) for value in values)


def _has_comparative_intent(text: str) -> bool:
    years = YEAR_RE.findall(text)
    return len(set(years)) >= 2 or bool(
        re.search(r"\b(change|changed|compared|increase|increased|decrease|decreased)\b", text)
    )


def _normalize(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))
