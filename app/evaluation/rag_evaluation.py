from __future__ import annotations

import json
import hashlib
import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field, field_validator

from app.services.corrective_retrieval import (
    CORRECTIVE_STRATEGY_LABEL,
    QUERY_REPAIR_VERSION,
    QueryRepairResult,
    query_repair_fingerprint,
    repair_financial_query,
    retrieve_with_correction,
)


DEFAULT_GOLDSET_PATH = Path("tests/fixtures/rag_eval_goldset.json")
DEFAULT_QUERY_EMBEDDING_CACHE_PATH = Path("reports/rag_eval/query_embedding_cache.json")
DEFAULT_CORRECTIVE_QUERY_EMBEDDING_CACHE_PATH = Path(
    "reports/rag_eval_corrective/corrective_query_embedding_cache.json"
)
DEFAULT_STRATEGY_LABEL = "current_hybrid_rrf_bm25_vector"
CHUNKING_V2_STRATEGY_LABEL = "hybrid_rrf_chunking_v2"
FINAL_V84_STRATEGY_LABEL = "final_v84_chunking_v2_corrective"
DEFAULT_TOP_K = 5
QUERY_EMBEDDING_CACHE_SCHEMA_VERSION = 1
CORRECTIVE_QUERY_EMBEDDING_CACHE_SCHEMA_VERSION = 1
RECALL_THRESHOLDS = (1, 3, 5)


class RagEvaluationBlocked(RuntimeError):
    """Raised when a real retrieval baseline would require unsafe prerequisites."""


class RagGoldCase(BaseModel):
    id: str
    company_folder: str
    document_name: str
    document_id: str | None = None
    owner_user_id: str | None = None
    question: str
    question_type: str
    expected_metric: str | None = None
    expected_aliases: list[str] = Field(default_factory=list)
    expected_values: list[str] = Field(default_factory=list)
    expected_current_value: str | None = None
    expected_comparative_value: str | None = None
    current_year: str | None = None
    comparative_year: str | None = None
    expected_sections: list[str] = Field(default_factory=list)
    expected_context_contains: list[str] = Field(default_factory=list)
    expected_row_labels: list[str] = Field(default_factory=list)
    expected_source_types: list[str] = Field(default_factory=list)
    expected_pages: list[int] = Field(default_factory=list)
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    graded_relevance: dict[str, int] = Field(default_factory=dict)
    unsupported_expected: bool = False
    notes: str | None = None

    @field_validator("id", "company_folder", "document_name", "question", "question_type")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be empty")
        return value

    @field_validator("expected_values", mode="after")
    @classmethod
    def _deduplicate_expected_values(cls, values: list[str]) -> list[str]:
        seen: set[str] = set()
        deduplicated: list[str] = []
        for value in values:
            if value not in seen:
                seen.add(value)
                deduplicated.append(value)
        return deduplicated


class RetrievedEvidence(BaseModel):
    rank: int
    content: str
    chunk_id: str | None = None
    document_id: str | None = None
    document_name: str | None = None
    chunk_index: int | None = None
    page_number: int | None = None
    section_heading: str | None = None
    table_index: int | None = None
    source_type: str | None = None
    retrieval_pass: str | None = None
    retrieval_passes: list[str] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)

    @classmethod
    def from_record(cls, record: dict[str, Any], *, rank: int) -> "RetrievedEvidence":
        chunk_id = record.get("chunk_id")
        if chunk_id is None and record.get("id") is not None:
            chunk_id = str(record["id"])
        scores: dict[str, float] = {}
        for key in (
            "similarity",
            "score",
            "hybrid_score",
            "vector_score",
            "keyword_score",
            "content_signal_score",
            "vector_distance",
            "corrective_fusion_score",
        ):
            if record.get(key) is not None:
                scores[key] = float(record[key])
        return cls(
            rank=rank,
            content=str(record.get("content") or ""),
            chunk_id=str(chunk_id) if chunk_id is not None else None,
            document_id=_optional_str(record.get("document_id")),
            document_name=_optional_str(
                record.get("document_name") or record.get("filename")
            ),
            chunk_index=_optional_int(record.get("chunk_index")),
            page_number=_optional_int(record.get("page_number") or record.get("page")),
            section_heading=_optional_str(
                record.get("section_heading") or record.get("section")
            ),
            table_index=_optional_int(record.get("table_index")),
            source_type=_optional_str(record.get("source_type")),
            retrieval_pass=_optional_str(record.get("retrieval_pass")),
            retrieval_passes=[
                str(value)
                for value in (record.get("retrieval_passes") or [])
                if value is not None
            ],
            scores=scores,
        )


class QueryEmbeddingCacheEntry(BaseModel):
    case_id: str
    question: str
    query_hash: str
    embedding: list[float]


class QueryEmbeddingCache(BaseModel):
    schema_version: int = QUERY_EMBEDDING_CACHE_SCHEMA_VERSION
    embedding_provider: str
    embedding_model: str
    embedding_dimension: int
    model_fingerprint: str
    created_at: str
    entries: list[QueryEmbeddingCacheEntry]

    def embedding_for_case(self, case: RagGoldCase) -> list[float]:
        matches = [entry for entry in self.entries if entry.case_id == case.id]
        if not matches:
            raise RagEvaluationBlocked(
                f"Query embedding cache is missing case_id={case.id}."
            )
        if len(matches) > 1:
            raise RagEvaluationBlocked(
                f"Query embedding cache has duplicate case_id={case.id} entries."
            )
        entry = matches[0]
        expected_hash = query_hash(case.question)
        if entry.question != case.question or entry.query_hash != expected_hash:
            raise RagEvaluationBlocked(
                f"Query embedding cache entry for case_id={case.id} is stale; "
                "the gold-set question text changed."
            )
        if len(entry.embedding) != self.embedding_dimension:
            raise RagEvaluationBlocked(
                f"Query embedding cache entry for case_id={case.id} has dimension "
                f"{len(entry.embedding)}, expected {self.embedding_dimension}."
            )
        return entry.embedding


class CorrectiveQueryEmbeddingCacheEntry(BaseModel):
    case_id: str
    original_question: str
    original_query_hash: str
    repaired_query: str
    repaired_query_hash: str
    repair_fingerprint: str
    embedding: list[float]


class CorrectiveQueryEmbeddingCache(BaseModel):
    schema_version: int = CORRECTIVE_QUERY_EMBEDDING_CACHE_SCHEMA_VERSION
    embedding_provider: str
    embedding_model: str
    embedding_dimension: int
    model_fingerprint: str
    query_repair_version: str
    query_repair_version_fingerprint: str
    created_at: str
    entries: list[CorrectiveQueryEmbeddingCacheEntry]

    def embedding_for_case(
        self,
        case: RagGoldCase,
        repair: QueryRepairResult,
    ) -> list[float]:
        matches = [entry for entry in self.entries if entry.case_id == case.id]
        if not matches:
            raise RagEvaluationBlocked(
                f"Corrective query embedding cache is missing case_id={case.id}."
            )
        if len(matches) > 1:
            raise RagEvaluationBlocked(
                f"Corrective query embedding cache has duplicate case_id={case.id} entries."
            )
        entry = matches[0]
        if entry.original_question != case.question or entry.original_query_hash != query_hash(case.question):
            raise RagEvaluationBlocked(
                f"Corrective query embedding cache entry for case_id={case.id} is stale; "
                "the gold-set question text changed."
            )
        if entry.repaired_query != repair.repaired_query or entry.repaired_query_hash != query_hash(repair.repaired_query):
            raise RagEvaluationBlocked(
                f"Corrective query embedding cache entry for case_id={case.id} is stale; "
                "the repaired query changed."
            )
        if entry.repair_fingerprint != repair.repair_fingerprint:
            raise RagEvaluationBlocked(
                f"Corrective query embedding cache entry for case_id={case.id} is stale; "
                "the repair fingerprint changed."
            )
        if len(entry.embedding) != self.embedding_dimension:
            raise RagEvaluationBlocked(
                f"Corrective query embedding cache entry for case_id={case.id} has dimension "
                f"{len(entry.embedding)}, expected {self.embedding_dimension}."
            )
        return entry.embedding


class CaseEvaluationResult(BaseModel):
    case_id: str
    status: str = "evaluated"
    blocker: str | None = None
    question: str
    question_type: str
    unsupported_expected: bool = False
    expected_document: str
    expected_metric: str | None
    expected_values: list[str]
    top_k: int
    strategy_label: str
    retrieved_chunk_ids: list[str | None]
    retrieved_document_ids: list[str | None]
    retrieved_document_names: list[str | None]
    retrieved_ranks: list[int]
    retrieved_scores: list[dict[str, float]]
    retrieved_pages: list[int | None]
    retrieved_sections: list[str | None]
    retrieved_table_indices: list[int | None]
    retrieved_source_types: list[str | None]
    retrieved_passes: list[list[str]]
    applicable_metrics: list[str]
    recall_at_k: bool
    recall_by_k: dict[str, bool]
    reciprocal_rank: float
    ndcg_at_k: float | None
    evidence_hit_at_k: bool
    metric_hit_at_k: bool
    value_hit_at_k: bool
    current_year_value_hit_at_k: bool
    comparative_year_value_hit_at_k: bool
    section_hit_at_k: bool
    table_evidence_hit_at_k: bool
    document_hit_at_k: bool
    page_hit_at_k: bool
    passed: bool
    failed_metrics: list[str]
    notes: list[str] = Field(default_factory=list)


class RagEvaluationSummary(BaseModel):
    status: str
    strategy_label: str
    strategy_metadata: list[str] = Field(default_factory=list)
    top_k: int
    goldset_path: str | None = None
    output_dir: str | None = None
    case_count: int
    evaluated_case_count: int
    blocked_case_count: int = 0
    answerable_case_count: int = 0
    unsupported_safety_case_count: int = 0
    unsupported_safety_pass_count: int = 0
    unsupported_safety_pass_rate: float | None = None
    recall_at_1: float | None = None
    recall_at_3: float | None = None
    recall_at_5: float | None = None
    answerable_recall_at_1: float | None = None
    answerable_recall_at_3: float | None = None
    answerable_recall_at_5: float | None = None
    mrr: float | None = None
    mean_ndcg_at_k: float | None = None
    evidence_hit_rate_at_k: float | None = None
    metric_hit_rate_at_k: float | None = None
    value_hit_rate_at_k: float | None = None
    current_year_value_hit_rate_at_k: float | None = None
    comparative_year_value_hit_rate_at_k: float | None = None
    section_hit_rate_at_k: float | None = None
    table_evidence_hit_rate_at_k: float | None = None
    document_hit_rate_at_k: float | None = None
    page_hit_rate_at_k: float | None = None
    breakdown_by_question_type: dict[str, dict[str, float | int]] = Field(
        default_factory=dict
    )
    blocker: str | None = None
    notes: list[str] = Field(default_factory=list)


Retriever = Callable[[RagGoldCase, int], list[RetrievedEvidence | dict[str, Any]]]


def load_goldset(path: str | Path = DEFAULT_GOLDSET_PATH) -> list[RagGoldCase]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("RAG evaluation gold set must be a JSON array.")
    cases = [RagGoldCase.model_validate(item) for item in payload]
    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("RAG evaluation gold set case ids must be unique.")
    return cases


def filter_goldset(
    cases: list[RagGoldCase],
    *,
    company_folder: str | None = None,
    case_id: str | None = None,
) -> list[RagGoldCase]:
    filtered = cases
    if company_folder:
        filtered = [case for case in filtered if case.company_folder == company_folder]
    if case_id:
        filtered = [case for case in filtered if case.id == case_id]
    return filtered


def evaluate_rag_goldset(
    cases: list[RagGoldCase],
    retriever: Retriever,
    *,
    top_k: int = DEFAULT_TOP_K,
    strategy_label: str = DEFAULT_STRATEGY_LABEL,
    strategy_metadata: list[str] | None = None,
    goldset_path: str | None = None,
    output_dir: str | None = None,
) -> tuple[RagEvaluationSummary, list[CaseEvaluationResult]]:
    results: list[CaseEvaluationResult] = []
    for case in cases:
        try:
            retrieved = _normalize_retrieved(retriever(case, top_k), top_k=top_k)
        except RagEvaluationBlocked as exc:
            results.append(
                blocked_case_result(
                    case,
                    blocker=str(exc),
                    top_k=top_k,
                    strategy_label=strategy_label,
                )
            )
            continue
        results.append(
            evaluate_case(
                case,
                retrieved,
                top_k=top_k,
                strategy_label=strategy_label,
            )
        )
    summary = build_summary(
        results,
        top_k=top_k,
        strategy_label=strategy_label,
        strategy_metadata=strategy_metadata,
        case_count=len(cases),
        goldset_path=goldset_path,
        output_dir=output_dir,
    )
    return summary, results


def evaluate_case(
    case: RagGoldCase,
    retrieved: list[RetrievedEvidence],
    *,
    top_k: int = DEFAULT_TOP_K,
    strategy_label: str = DEFAULT_STRATEGY_LABEL,
) -> CaseEvaluationResult:
    top = retrieved[:top_k]
    relevance_grades = _ranked_relevance_grades(case, top)
    relevant_ranks = [
        evidence.rank for evidence, grade in zip(top, relevance_grades) if grade > 0
    ]
    first_relevant_rank = min(relevant_ranks) if relevant_ranks else None
    reciprocal_rank = 1.0 / first_relevant_rank if first_relevant_rank else 0.0
    recall_by_k = {
        str(threshold): any(grade > 0 for grade in relevance_grades[:threshold])
        for threshold in RECALL_THRESHOLDS
    }

    evidence_hit = _evidence_hit(case, top)
    metric_hit = _metric_hit(case, top)
    value_hit = _value_hit(case, top)
    current_value_hit = _value_hit(case, top, values=[case.expected_current_value])
    comparative_value_hit = _value_hit(
        case,
        top,
        values=[case.expected_comparative_value],
    )
    section_hit = _section_hit(case, top)
    table_hit = _table_evidence_hit(case, top)
    document_hit = _document_hit(case, top)
    page_hit = _page_hit(case, top)

    failed_metrics = _failed_metrics(
        case,
        recall=bool(first_relevant_rank),
        evidence_hit=evidence_hit,
        metric_hit=metric_hit,
        value_hit=value_hit,
        current_value_hit=current_value_hit,
        comparative_value_hit=comparative_value_hit,
        section_hit=section_hit,
        table_hit=table_hit,
        document_hit=document_hit,
        page_hit=page_hit,
    )
    notes = []
    if case.unsupported_expected:
        notes.append("Unsupported question; retrieval is not rewarded for inventing answer evidence.")
    if case.notes:
        notes.append(case.notes)

    return CaseEvaluationResult(
        case_id=case.id,
        status="evaluated",
        question=case.question,
        question_type=case.question_type,
        unsupported_expected=case.unsupported_expected,
        expected_document=case.document_name,
        expected_metric=case.expected_metric,
        expected_values=_case_expected_values(case),
        top_k=top_k,
        strategy_label=strategy_label,
        retrieved_chunk_ids=[evidence.chunk_id for evidence in top],
        retrieved_document_ids=[evidence.document_id for evidence in top],
        retrieved_document_names=[evidence.document_name for evidence in top],
        retrieved_ranks=[evidence.rank for evidence in top],
        retrieved_scores=[evidence.scores for evidence in top],
        retrieved_pages=[evidence.page_number for evidence in top],
        retrieved_sections=[evidence.section_heading for evidence in top],
        retrieved_table_indices=[evidence.table_index for evidence in top],
        retrieved_source_types=[evidence.source_type for evidence in top],
        retrieved_passes=[evidence.retrieval_passes for evidence in top],
        applicable_metrics=_applicable_metrics(case),
        recall_at_k=bool(first_relevant_rank),
        recall_by_k=recall_by_k,
        reciprocal_rank=reciprocal_rank,
        ndcg_at_k=_ndcg_at_k(case, relevance_grades, top_k=top_k),
        evidence_hit_at_k=evidence_hit,
        metric_hit_at_k=metric_hit,
        value_hit_at_k=value_hit,
        current_year_value_hit_at_k=current_value_hit,
        comparative_year_value_hit_at_k=comparative_value_hit,
        section_hit_at_k=section_hit,
        table_evidence_hit_at_k=table_hit,
        document_hit_at_k=document_hit,
        page_hit_at_k=page_hit,
        passed=not failed_metrics,
        failed_metrics=failed_metrics,
        notes=notes,
    )


def blocked_case_result(
    case: RagGoldCase,
    *,
    blocker: str,
    top_k: int = DEFAULT_TOP_K,
    strategy_label: str = DEFAULT_STRATEGY_LABEL,
) -> CaseEvaluationResult:
    return CaseEvaluationResult(
        case_id=case.id,
        status="blocked",
        blocker=blocker,
        question=case.question,
        question_type=case.question_type,
        unsupported_expected=case.unsupported_expected,
        expected_document=case.document_name,
        expected_metric=case.expected_metric,
        expected_values=_case_expected_values(case),
        top_k=top_k,
        strategy_label=strategy_label,
        retrieved_chunk_ids=[],
        retrieved_document_ids=[],
        retrieved_document_names=[],
        retrieved_ranks=[],
        retrieved_scores=[],
        retrieved_pages=[],
        retrieved_sections=[],
        retrieved_table_indices=[],
        retrieved_source_types=[],
        retrieved_passes=[],
        applicable_metrics=[],
        recall_at_k=False,
        recall_by_k={str(threshold): False for threshold in RECALL_THRESHOLDS},
        reciprocal_rank=0.0,
        ndcg_at_k=None,
        evidence_hit_at_k=False,
        metric_hit_at_k=False,
        value_hit_at_k=False,
        current_year_value_hit_at_k=False,
        comparative_year_value_hit_at_k=False,
        section_hit_at_k=False,
        table_evidence_hit_at_k=False,
        document_hit_at_k=False,
        page_hit_at_k=False,
        passed=False,
        failed_metrics=[],
        notes=["Blocked case; no retrieval metrics were fabricated."],
    )


def build_summary(
    results: list[CaseEvaluationResult],
    *,
    top_k: int,
    strategy_label: str,
    strategy_metadata: list[str] | None = None,
    case_count: int | None = None,
    goldset_path: str | None = None,
    output_dir: str | None = None,
) -> RagEvaluationSummary:
    evaluated_results = [result for result in results if result.status == "evaluated"]
    answerable_results = [
        result for result in evaluated_results if not result.unsupported_expected
    ]
    unsupported_results = [
        result for result in evaluated_results if result.unsupported_expected
    ]
    blocked_count = sum(1 for result in results if result.status == "blocked")
    evaluated = len(evaluated_results)
    if blocked_count and evaluated:
        status = "partial"
    elif blocked_count:
        status = "blocked"
    else:
        status = "completed"
    return RagEvaluationSummary(
        status=status,
        strategy_label=strategy_label,
        strategy_metadata=strategy_metadata or [],
        top_k=top_k,
        goldset_path=goldset_path,
        output_dir=output_dir,
        case_count=case_count if case_count is not None else evaluated,
        evaluated_case_count=evaluated,
        blocked_case_count=blocked_count,
        answerable_case_count=len(answerable_results),
        unsupported_safety_case_count=len(unsupported_results),
        unsupported_safety_pass_count=sum(
            1 for result in unsupported_results if result.passed
        ),
        unsupported_safety_pass_rate=_mean_bool(
            result.passed for result in unsupported_results
        ),
        recall_at_1=_mean_bool(result.recall_by_k.get("1", False) for result in evaluated_results),
        recall_at_3=_mean_bool(result.recall_by_k.get("3", False) for result in evaluated_results),
        recall_at_5=_mean_bool(result.recall_by_k.get("5", False) for result in evaluated_results),
        answerable_recall_at_1=_mean_bool(
            result.recall_by_k.get("1", False) for result in answerable_results
        ),
        answerable_recall_at_3=_mean_bool(
            result.recall_by_k.get("3", False) for result in answerable_results
        ),
        answerable_recall_at_5=_mean_bool(
            result.recall_by_k.get("5", False) for result in answerable_results
        ),
        mrr=_mean_float(result.reciprocal_rank for result in evaluated_results),
        mean_ndcg_at_k=_mean_optional(result.ndcg_at_k for result in evaluated_results),
        evidence_hit_rate_at_k=_mean_applicable(
            evaluated_results,
            "evidence_hit_at_k",
            "evidence_hit_at_k",
        ),
        metric_hit_rate_at_k=_mean_applicable(
            evaluated_results,
            "metric_hit_at_k",
            "metric_hit_at_k",
        ),
        value_hit_rate_at_k=_mean_applicable(
            evaluated_results,
            "value_hit_at_k",
            "value_hit_at_k",
        ),
        current_year_value_hit_rate_at_k=_mean_applicable(
            evaluated_results,
            "current_year_value_hit_at_k",
            "current_year_value_hit_at_k",
        ),
        comparative_year_value_hit_rate_at_k=_mean_applicable(
            evaluated_results,
            "comparative_year_value_hit_at_k",
            "comparative_year_value_hit_at_k",
        ),
        section_hit_rate_at_k=_mean_applicable(
            evaluated_results,
            "section_hit_at_k",
            "section_hit_at_k",
        ),
        table_evidence_hit_rate_at_k=_mean_applicable(
            evaluated_results,
            "table_evidence_hit_at_k",
            "table_evidence_hit_at_k",
        ),
        document_hit_rate_at_k=_mean_applicable(
            evaluated_results,
            "document_hit_at_k",
            "document_hit_at_k",
        ),
        page_hit_rate_at_k=_mean_applicable(
            evaluated_results,
            "page_hit_at_k",
            "page_hit_at_k",
        ),
        breakdown_by_question_type=_breakdown_by_question_type(evaluated_results),
    )


def build_blocked_summary(
    *,
    blocker: str,
    strategy_label: str = DEFAULT_STRATEGY_LABEL,
    strategy_metadata: list[str] | None = None,
    top_k: int = DEFAULT_TOP_K,
    case_count: int = 0,
    goldset_path: str | None = None,
    output_dir: str | None = None,
) -> RagEvaluationSummary:
    return RagEvaluationSummary(
        status="blocked",
        strategy_label=strategy_label,
        strategy_metadata=strategy_metadata or [],
        top_k=top_k,
        goldset_path=goldset_path,
        output_dir=output_dir,
        case_count=case_count,
        evaluated_case_count=0,
        blocked_case_count=case_count,
        blocker=blocker,
        notes=[
            "No baseline metrics were fabricated.",
            "Run again only when a safe local indexed retrieval environment is available.",
        ],
    )


def write_reports(
    output_dir: str | Path,
    summary: RagEvaluationSummary,
    results: list[CaseEvaluationResult],
    *,
    write_json: bool = True,
    write_markdown: bool = True,
) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    if write_json:
        (output_path / "summary.json").write_text(
            json.dumps(summary.model_dump(mode="json"), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        with (output_path / "cases.jsonl").open("w", encoding="utf-8") as handle:
            for result in results:
                handle.write(json.dumps(result.model_dump(mode="json"), sort_keys=True))
                handle.write("\n")
    if write_markdown:
        (output_path / "summary.md").write_text(
            render_summary_markdown(summary, results),
            encoding="utf-8",
        )


def render_summary_markdown(
    summary: RagEvaluationSummary,
    results: list[CaseEvaluationResult],
) -> str:
    lines = [
        "# Financial RAG Evaluation Summary",
        "",
        f"- Status: {summary.status}",
        f"- Strategy: {summary.strategy_label}",
        f"- Top K: {summary.top_k}",
        f"- Cases: {summary.evaluated_case_count}/{summary.case_count}",
        f"- Blocked cases: {summary.blocked_case_count}",
    ]
    if summary.strategy_metadata:
        lines.append(f"- Strategy metadata: {', '.join(summary.strategy_metadata)}")
    if summary.blocker:
        lines.append(f"- Blocker: {summary.blocker}")
    if summary.status in {"completed", "partial"}:
        lines.extend(
            [
                f"- Overall Recall@1 (all evaluated cases): {_format_rate(summary.recall_at_1)}",
                f"- Overall Recall@3 (all evaluated cases): {_format_rate(summary.recall_at_3)}",
                f"- Overall Recall@5 (all evaluated cases): {_format_rate(summary.recall_at_5)}",
                f"- Answerable cases: {summary.answerable_case_count}",
                f"- Answerable-case Recall@1: {_format_rate(summary.answerable_recall_at_1)}",
                f"- Answerable-case Recall@3: {_format_rate(summary.answerable_recall_at_3)}",
                f"- Answerable-case Recall@5: {_format_rate(summary.answerable_recall_at_5)}",
                f"- Unsupported safety cases: {summary.unsupported_safety_case_count}",
                f"- Unsupported safety passes: {summary.unsupported_safety_pass_count}",
                f"- Unsupported safety pass rate: {_format_rate(summary.unsupported_safety_pass_rate)}",
                f"- MRR: {_format_rate(summary.mrr)}",
                f"- Mean nDCG@K: {_format_rate(summary.mean_ndcg_at_k)}",
                f"- Evidence Hit@K: {_format_rate(summary.evidence_hit_rate_at_k)}",
                f"- Metric Hit@K: {_format_rate(summary.metric_hit_rate_at_k)}",
                f"- Value Hit@K: {_format_rate(summary.value_hit_rate_at_k)}",
                f"- Current-Year Value Hit@K: {_format_rate(summary.current_year_value_hit_rate_at_k)}",
                f"- Comparative-Year Value Hit@K: {_format_rate(summary.comparative_year_value_hit_rate_at_k)}",
                f"- Section Hit@K: {_format_rate(summary.section_hit_rate_at_k)}",
                f"- Table Evidence Hit@K: {_format_rate(summary.table_evidence_hit_rate_at_k)}",
                f"- Document Hit@K: {_format_rate(summary.document_hit_rate_at_k)}",
                f"- Page Hit@K: {_format_rate(summary.page_hit_rate_at_k)}",
                "",
                "## Breakdown By Question Type",
                "",
                "| Question type | Cases | Recall@K | Evidence Hit@K | Value Hit@K |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for question_type, metrics in sorted(summary.breakdown_by_question_type.items()):
            lines.append(
                "| {question_type} | {count} | {recall} | {evidence} | {value} |".format(
                    question_type=question_type,
                    count=metrics["case_count"],
                    recall=_format_rate(float(metrics["recall_at_k_rate"])),
                    evidence=_format_rate(float(metrics["evidence_hit_rate_at_k"])),
                    value=_format_rate(float(metrics["value_hit_rate_at_k"])),
                )
            )
        lines.extend(["", "## Case Results", ""])
        for result in results:
            status = "pass" if result.passed else "fail"
            if result.status == "blocked":
                lines.append(
                    f"- {result.case_id} ({result.question_type}): blocked; "
                    f"blocker={result.blocker}"
                )
                continue
            lines.append(
                f"- {result.case_id} ({result.question_type}): {status}; "
                f"recall={result.recall_at_k}; rr={result.reciprocal_rank:.3f}; "
                f"failures={', '.join(result.failed_metrics) or 'none'}"
            )
    if summary.notes:
        lines.extend(["", "## Notes", ""])
        lines.extend(f"- {note}" for note in summary.notes)
    lines.append("")
    return "\n".join(lines)


def embedding_config_metadata() -> dict[str, str | int | bool]:
    from app.core.config import settings

    return {
        "embedding_provider": settings.EMBEDDING_PROVIDER,
        "embedding_model": settings.embedding_model_id,
        "embedding_dimension": int(settings.embedding_dimension),
        "embedding_api_base": settings.EMBEDDING_API_BASE,
        "embedding_truncate": bool(settings.EMBEDDING_TRUNCATE),
    }


def embedding_config_fingerprint(
    metadata: dict[str, str | int | bool] | None = None,
) -> str:
    material = metadata if metadata is not None else embedding_config_metadata()
    return hashlib.sha256(
        json.dumps(material, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def query_hash(question: str) -> str:
    return hashlib.sha256(normalize_text(question).encode("utf-8")).hexdigest()


def build_query_embedding_cache(
    cases: list[RagGoldCase],
    cache_path: str | Path = DEFAULT_QUERY_EMBEDDING_CACHE_PATH,
    *,
    allow_external_embedding: bool = False,
) -> QueryEmbeddingCache:
    from app.core.config import settings

    if not allow_external_embedding and not settings.E2E_TEST_MODE:
        raise RagEvaluationBlocked(
            "Building the query embedding cache requires --allow-external-embedding "
            "because it may call the production embedding provider."
        )

    from app.services.embedding_service import embed_text

    metadata = embedding_config_metadata()
    embedding_dimension = int(metadata["embedding_dimension"])
    entries: list[QueryEmbeddingCacheEntry] = []
    for case in cases:
        embedding = embed_text(case.question)
        if len(embedding) != embedding_dimension:
            raise RagEvaluationBlocked(
                f"Embedding dimension mismatch for case_id={case.id}: "
                f"expected {embedding_dimension}, got {len(embedding)}."
            )
        entries.append(
            QueryEmbeddingCacheEntry(
                case_id=case.id,
                question=case.question,
                query_hash=query_hash(case.question),
                embedding=[float(value) for value in embedding],
            )
        )

    cache = QueryEmbeddingCache(
        schema_version=QUERY_EMBEDDING_CACHE_SCHEMA_VERSION,
        embedding_provider=str(metadata["embedding_provider"]),
        embedding_model=str(metadata["embedding_model"]),
        embedding_dimension=embedding_dimension,
        model_fingerprint=embedding_config_fingerprint(metadata),
        created_at=datetime.now(timezone.utc).isoformat(),
        entries=entries,
    )
    write_query_embedding_cache(cache_path, cache)
    return cache


def write_query_embedding_cache(
    cache_path: str | Path,
    cache: QueryEmbeddingCache,
) -> None:
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(cache.model_dump(mode="json"), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def load_query_embedding_cache(
    cache_path: str | Path,
    cases: list[RagGoldCase],
) -> QueryEmbeddingCache:
    path = Path(cache_path)
    if not path.exists():
        raise RagEvaluationBlocked(
            f"Query embedding cache is missing: {path}. Build it with "
            "--build-query-embedding-cache --allow-external-embedding after owner approval."
        )
    cache = QueryEmbeddingCache.model_validate_json(path.read_text(encoding="utf-8"))
    validate_query_embedding_cache(cache, cases)
    return cache


def validate_query_embedding_cache(
    cache: QueryEmbeddingCache,
    cases: list[RagGoldCase],
) -> None:
    metadata = embedding_config_metadata()
    expected_dimension = int(metadata["embedding_dimension"])
    expected_fingerprint = embedding_config_fingerprint(metadata)
    if cache.schema_version != QUERY_EMBEDDING_CACHE_SCHEMA_VERSION:
        raise RagEvaluationBlocked(
            f"Unsupported query embedding cache schema_version={cache.schema_version}."
        )
    if cache.embedding_provider != str(metadata["embedding_provider"]):
        raise RagEvaluationBlocked(
            "Query embedding cache provider does not match current embedding configuration."
        )
    if cache.embedding_model != str(metadata["embedding_model"]):
        raise RagEvaluationBlocked(
            "Query embedding cache model does not match current embedding configuration."
        )
    if cache.embedding_dimension != expected_dimension:
        raise RagEvaluationBlocked(
            f"Query embedding cache dimension {cache.embedding_dimension} does not "
            f"match current embedding dimension {expected_dimension}."
        )
    if cache.model_fingerprint != expected_fingerprint:
        raise RagEvaluationBlocked(
            "Query embedding cache fingerprint does not match current embedding configuration."
        )

    seen: set[str] = set()
    for entry in cache.entries:
        if entry.case_id in seen:
            raise RagEvaluationBlocked(
                f"Query embedding cache has duplicate case_id={entry.case_id} entries."
            )
        seen.add(entry.case_id)
        if len(entry.embedding) != cache.embedding_dimension:
            raise RagEvaluationBlocked(
                f"Query embedding cache entry case_id={entry.case_id} has dimension "
                f"{len(entry.embedding)}, expected {cache.embedding_dimension}."
            )

    for case in cases:
        cache.embedding_for_case(case)


def build_corrective_query_embedding_cache(
    cases: list[RagGoldCase],
    cache_path: str | Path = DEFAULT_CORRECTIVE_QUERY_EMBEDDING_CACHE_PATH,
    *,
    allow_external_embedding: bool = False,
) -> CorrectiveQueryEmbeddingCache:
    from app.core.config import settings

    if not allow_external_embedding and not settings.E2E_TEST_MODE:
        raise RagEvaluationBlocked(
            "Building the corrective query embedding cache requires "
            "--allow-external-embedding because it may call the production embedding provider."
        )

    from app.services.embedding_service import embed_text

    metadata = embedding_config_metadata()
    embedding_dimension = int(metadata["embedding_dimension"])
    entries: list[CorrectiveQueryEmbeddingCacheEntry] = []
    for case in cases:
        repair = repair_financial_query(case.question)
        if not repair.repair_applied:
            continue
        embedding = embed_text(repair.repaired_query)
        if len(embedding) != embedding_dimension:
            raise RagEvaluationBlocked(
                f"Corrective embedding dimension mismatch for case_id={case.id}: "
                f"expected {embedding_dimension}, got {len(embedding)}."
            )
        entries.append(
            CorrectiveQueryEmbeddingCacheEntry(
                case_id=case.id,
                original_question=case.question,
                original_query_hash=query_hash(case.question),
                repaired_query=repair.repaired_query,
                repaired_query_hash=query_hash(repair.repaired_query),
                repair_fingerprint=repair.repair_fingerprint,
                embedding=[float(value) for value in embedding],
            )
        )

    cache = CorrectiveQueryEmbeddingCache(
        schema_version=CORRECTIVE_QUERY_EMBEDDING_CACHE_SCHEMA_VERSION,
        embedding_provider=str(metadata["embedding_provider"]),
        embedding_model=str(metadata["embedding_model"]),
        embedding_dimension=embedding_dimension,
        model_fingerprint=embedding_config_fingerprint(metadata),
        query_repair_version=QUERY_REPAIR_VERSION,
        query_repair_version_fingerprint=query_repair_fingerprint(),
        created_at=datetime.now(timezone.utc).isoformat(),
        entries=entries,
    )
    write_corrective_query_embedding_cache(cache_path, cache)
    return cache


def write_corrective_query_embedding_cache(
    cache_path: str | Path,
    cache: CorrectiveQueryEmbeddingCache,
) -> None:
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(cache.model_dump(mode="json"), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def load_corrective_query_embedding_cache(
    cache_path: str | Path,
    cases: list[RagGoldCase],
) -> CorrectiveQueryEmbeddingCache:
    path = Path(cache_path)
    if not path.exists():
        raise RagEvaluationBlocked(
            f"Corrective query embedding cache is missing: {path}. Build it with "
            "--build-corrective-query-embedding-cache --allow-external-embedding "
            "after owner approval."
        )
    cache = CorrectiveQueryEmbeddingCache.model_validate_json(
        path.read_text(encoding="utf-8")
    )
    validate_corrective_query_embedding_cache(cache, cases)
    return cache


def validate_corrective_query_embedding_cache(
    cache: CorrectiveQueryEmbeddingCache,
    cases: list[RagGoldCase],
) -> None:
    metadata = embedding_config_metadata()
    expected_dimension = int(metadata["embedding_dimension"])
    expected_fingerprint = embedding_config_fingerprint(metadata)
    if cache.schema_version != CORRECTIVE_QUERY_EMBEDDING_CACHE_SCHEMA_VERSION:
        raise RagEvaluationBlocked(
            "Unsupported corrective query embedding cache "
            f"schema_version={cache.schema_version}."
        )
    if cache.embedding_provider != str(metadata["embedding_provider"]):
        raise RagEvaluationBlocked(
            "Corrective query embedding cache provider does not match current embedding configuration."
        )
    if cache.embedding_model != str(metadata["embedding_model"]):
        raise RagEvaluationBlocked(
            "Corrective query embedding cache model does not match current embedding configuration."
        )
    if cache.embedding_dimension != expected_dimension:
        raise RagEvaluationBlocked(
            f"Corrective query embedding cache dimension {cache.embedding_dimension} does not "
            f"match current embedding dimension {expected_dimension}."
        )
    if cache.model_fingerprint != expected_fingerprint:
        raise RagEvaluationBlocked(
            "Corrective query embedding cache fingerprint does not match current embedding configuration."
        )
    if cache.query_repair_version != QUERY_REPAIR_VERSION:
        raise RagEvaluationBlocked(
            "Corrective query embedding cache repair version does not match current repair rules."
        )
    if cache.query_repair_version_fingerprint != query_repair_fingerprint():
        raise RagEvaluationBlocked(
            "Corrective query embedding cache repair fingerprint does not match current repair rules."
        )

    repairs_by_case = {
        case.id: repair_financial_query(case.question)
        for case in cases
    }
    required_case_ids = {
        case_id
        for case_id, repair in repairs_by_case.items()
        if repair.repair_applied
    }
    seen: set[str] = set()
    for entry in cache.entries:
        if entry.case_id in seen:
            raise RagEvaluationBlocked(
                f"Corrective query embedding cache has duplicate case_id={entry.case_id} entries."
            )
        seen.add(entry.case_id)
        if entry.case_id not in required_case_ids:
            raise RagEvaluationBlocked(
                f"Corrective query embedding cache has stale case_id={entry.case_id} entry."
            )
        if len(entry.embedding) != cache.embedding_dimension:
            raise RagEvaluationBlocked(
                f"Corrective query embedding cache entry case_id={entry.case_id} has dimension "
                f"{len(entry.embedding)}, expected {cache.embedding_dimension}."
            )

    missing_case_ids = sorted(required_case_ids - seen)
    if missing_case_ids:
        raise RagEvaluationBlocked(
            "Corrective query embedding cache is missing case ids: "
            + ", ".join(missing_case_ids)
        )

    for case in cases:
        repair = repairs_by_case[case.id]
        if repair.repair_applied:
            cache.embedding_for_case(case, repair)


class ProductionRetrievalAdapter:
    """Read-only adapter over the current production retrieval function."""

    def __init__(
        self,
        *,
        strategy_label: str = DEFAULT_STRATEGY_LABEL,
        owner_user_id: str | None = None,
        query_embedding_cache: QueryEmbeddingCache | None = None,
        offline: bool = False,
        allow_external_embedding: bool = False,
        resolve_documents: bool = True,
    ) -> None:
        self.strategy_label = strategy_label
        self.owner_user_id = owner_user_id
        self.query_embedding_cache = query_embedding_cache
        self.offline = offline
        self.allow_external_embedding = allow_external_embedding
        self.resolve_documents = resolve_documents

    def __call__(self, case: RagGoldCase, top_k: int) -> list[RetrievedEvidence]:
        from app.core.config import settings

        if self.query_embedding_cache is not None:
            query_embedding = self.query_embedding_cache.embedding_for_case(case)
        elif self.offline:
            raise RagEvaluationBlocked(
                "Offline RAG evaluation requires --use-query-embedding-cache."
            )
        elif not settings.E2E_TEST_MODE and not self.allow_external_embedding:
            raise RagEvaluationBlocked(
                "Live embedding calls are disabled for offline RAG evaluation. "
                "Build or use a query embedding cache, or pass --allow-external-embedding "
                "for an explicitly owner-approved cache build."
            )
        else:
            from app.services.embedding_service import embed_text

            query_embedding = embed_text(case.question)
        owner_user_id = case.owner_user_id or self.owner_user_id
        if not owner_user_id:
            raise RagEvaluationBlocked(
                "Production retrieval requires owner_user_id for document isolation."
            )
        try:
            from app.db.vector_store import search_hybrid_chunk_records

            document_id = (
                _resolve_indexed_document_id(case, owner_user_id)
                if self.resolve_documents
                else case.document_id
            )
            if self.resolve_documents and document_id:
                _assert_document_has_vectors(case, owner_user_id, document_id)
            records = search_hybrid_chunk_records(
                query=case.question,
                query_embedding=query_embedding,
                filename=case.document_name,
                top_k=top_k,
                owner_user_id=owner_user_id,
                document_id=document_id or "",
            )
        except Exception as exc:  # pragma: no cover - exercised by CLI integration.
            if isinstance(exc, RagEvaluationBlocked):
                raise
            raise RagEvaluationBlocked(
                f"Production retrieval baseline unavailable: {exc.__class__.__name__}: {exc}"
            ) from exc
        return _normalize_retrieved(records, top_k=top_k)


class CorrectiveProductionRetrievalAdapter:
    """Read-only adapter for the corrective one-retry retrieval strategy."""

    def __init__(
        self,
        *,
        strategy_label: str = CORRECTIVE_STRATEGY_LABEL,
        owner_user_id: str | None = None,
        query_embedding_cache: QueryEmbeddingCache | None = None,
        corrective_query_embedding_cache: CorrectiveQueryEmbeddingCache | None = None,
        offline: bool = False,
        allow_external_embedding: bool = False,
        resolve_documents: bool = True,
    ) -> None:
        self.strategy_label = strategy_label
        self.owner_user_id = owner_user_id
        self.query_embedding_cache = query_embedding_cache
        self.corrective_query_embedding_cache = corrective_query_embedding_cache
        self.offline = offline
        self.allow_external_embedding = allow_external_embedding
        self.resolve_documents = resolve_documents

    def __call__(self, case: RagGoldCase, top_k: int) -> list[RetrievedEvidence]:
        from app.core.config import settings

        if self.query_embedding_cache is not None:
            query_embedding = self.query_embedding_cache.embedding_for_case(case)
        elif self.offline:
            raise RagEvaluationBlocked(
                "Offline corrective RAG evaluation requires --use-query-embedding-cache."
            )
        elif not settings.E2E_TEST_MODE and not self.allow_external_embedding:
            raise RagEvaluationBlocked(
                "Live original-query embedding calls are disabled for corrective RAG evaluation. "
                "Use the existing query embedding cache, or pass --allow-external-embedding "
                "for an explicitly owner-approved cache build."
            )
        else:
            from app.services.embedding_service import embed_text

            query_embedding = embed_text(case.question)

        owner_user_id = case.owner_user_id or self.owner_user_id
        if not owner_user_id:
            raise RagEvaluationBlocked(
                "Production retrieval requires owner_user_id for document isolation."
            )

        try:
            from app.db.vector_store import search_hybrid_chunk_records

            document_id = (
                _resolve_indexed_document_id(case, owner_user_id)
                if self.resolve_documents
                else case.document_id
            )
            if self.resolve_documents and document_id:
                _assert_document_has_vectors(case, owner_user_id, document_id)

            active_repair: QueryRepairResult | None = None

            def embed_repaired_query(repaired_query: str) -> list[float]:
                nonlocal active_repair
                active_repair = repair_financial_query(case.question)
                if not active_repair.repair_applied:
                    raise RagEvaluationBlocked(
                        f"No corrective repair is available for case_id={case.id}."
                    )
                if active_repair.repaired_query != repaired_query:
                    raise RagEvaluationBlocked(
                        f"Corrective repair changed during evaluation for case_id={case.id}."
                    )
                if self.corrective_query_embedding_cache is not None:
                    return self.corrective_query_embedding_cache.embedding_for_case(
                        case,
                        active_repair,
                    )
                if self.offline:
                    raise RagEvaluationBlocked(
                        "Offline corrective RAG evaluation requires "
                        "--use-corrective-query-embedding-cache."
                    )
                if not settings.E2E_TEST_MODE and not self.allow_external_embedding:
                    raise RagEvaluationBlocked(
                        "Live corrective-query embedding calls are disabled. Build or use "
                        "the corrective query embedding cache after owner approval."
                    )
                from app.services.embedding_service import embed_text

                return embed_text(repaired_query)

            result = retrieve_with_correction(
                query=case.question,
                query_embedding=query_embedding,
                search_fn=search_hybrid_chunk_records,
                embed_fn=embed_repaired_query,
                filename=case.document_name,
                top_k=top_k,
                owner_user_id=owner_user_id,
                document_id=document_id or "",
            )
        except Exception as exc:  # pragma: no cover - exercised by CLI integration.
            if isinstance(exc, RagEvaluationBlocked):
                raise
            raise RagEvaluationBlocked(
                f"Corrective production retrieval unavailable: {exc.__class__.__name__}: {exc}"
            ) from exc
        return _normalize_retrieved(result.results, top_k=top_k)


def _resolve_indexed_document_id(case: RagGoldCase, owner_user_id: str) -> str:
    try:
        from app.db.document_store import get_document_by_id, list_documents

        if case.document_id:
            document = get_document_by_id(case.document_id, owner_user_id)
            if document is None:
                raise RagEvaluationBlocked(
                    f"owner_scope_mismatch: case_id={case.id} "
                    f"document_id={case.document_id} is not owned by owner_user_id={owner_user_id}."
                )
            if document.get("status") != "indexed":
                raise RagEvaluationBlocked(
                    f"document_status_not_indexed: case_id={case.id} "
                    f"document_id={case.document_id} status={document.get('status')}."
                )
            return str(document["document_id"])

        documents = list_documents(owner_user_id)
        matches = _owner_scoped_filename_matches(documents, case.document_name)
    except RagEvaluationBlocked:
        raise
    except Exception as exc:
        raise RagEvaluationBlocked(
            f"filename_resolution_failed: case_id={case.id} "
            f"{exc.__class__.__name__}: {exc}"
        ) from exc

    if not matches:
        raise RagEvaluationBlocked(
            f"indexed_document_not_found: case_id={case.id} "
            f"filename={case.document_name!r} was not found for owner_user_id={owner_user_id}."
        )
    if len(matches) > 1:
        raise RagEvaluationBlocked(
            f"duplicate_document_match: case_id={case.id} "
            f"{len(matches)} documents match filename={case.document_name!r} "
            f"for owner_user_id={owner_user_id}."
        )
    document = matches[0]
    if document.get("status") != "indexed":
        raise RagEvaluationBlocked(
            f"document_status_not_indexed: case_id={case.id} "
            f"filename={case.document_name!r} status={document.get('status')} "
            f"for owner_user_id={owner_user_id}."
        )
    return str(document["document_id"])


def _owner_scoped_filename_matches(
    documents: list[dict],
    expected_filename: str,
) -> list[dict]:
    exact = [
        document
        for document in documents
        if document.get("filename") == expected_filename
    ]
    if exact:
        return exact

    expected_normalized = _normalize_filename(expected_filename)
    return [
        document
        for document in documents
        if _normalize_filename(document.get("filename")) == expected_normalized
    ]


def _normalize_filename(value: Any) -> str:
    filename = str(value or "").replace("\\", "/").rsplit("/", 1)[-1]
    return normalize_text(filename)


def _assert_document_has_vectors(
    case: RagGoldCase,
    owner_user_id: str,
    document_id: str,
) -> None:
    try:
        from app.db.vector_store import count_chunks_by_document

        chunk_count = count_chunks_by_document(document_id, owner_user_id)
    except Exception as exc:
        raise RagEvaluationBlocked(
            f"filename_resolution_failed: case_id={case.id} vector count lookup failed: "
            f"{exc.__class__.__name__}: {exc}"
        ) from exc
    if chunk_count <= 0:
        raise RagEvaluationBlocked(
            f"no_vectors_for_document: case_id={case.id} document_id={document_id} "
            f"has no vector rows for owner_user_id={owner_user_id}."
        )


def normalize_text(value: str | None) -> str:
    if value is None:
        return ""
    value = (
        str(value)
        .replace("\u2212", "-")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
    )
    return re.sub(r"\s+", " ", value.casefold()).strip()


def parse_decimal_value(value: str | int | float | Decimal | None) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, Decimal):
        return value
    raw = str(value).strip()
    if not raw:
        return None
    raw = (
        raw.replace("\u2212", "-")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .strip()
    )
    negative = False
    if raw.startswith("(") and raw.endswith(")"):
        negative = True
        raw = raw[1:-1].strip()
    raw = re.sub(r"^(rm|myr)\s*", "", raw, flags=re.IGNORECASE)
    raw = raw.replace(",", "").replace(" ", "")
    if raw.startswith("-"):
        negative = not negative
        raw = raw[1:]
    if not re.fullmatch(r"\d+(?:\.\d+)?", raw):
        return None
    try:
        decimal = Decimal(raw)
    except InvalidOperation:
        return None
    return -decimal if negative else decimal


def contains_decimal_value(text: str, expected_value: str | Decimal | None) -> bool:
    expected = parse_decimal_value(expected_value)
    if expected is None:
        return False
    return any(value == expected for value in extract_decimal_values(text))


def extract_decimal_values(text: str) -> list[Decimal]:
    values: list[Decimal] = []
    normalized = (
        text.replace("\u2212", "-")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
    )
    pattern = re.compile(
        r"\(?\s*-?\s*(?:RM|MYR)?\s*\d[\d,\s]*(?:\.\d+)?\s*\)?",
        flags=re.IGNORECASE,
    )
    for match in pattern.finditer(normalized):
        value = parse_decimal_value(match.group(0))
        if value is not None:
            values.append(value)
    return values


def _normalize_retrieved(
    retrieved: list[RetrievedEvidence | dict[str, Any]],
    *,
    top_k: int,
) -> list[RetrievedEvidence]:
    normalized: list[RetrievedEvidence] = []
    for index, item in enumerate(retrieved[:top_k], start=1):
        if isinstance(item, RetrievedEvidence):
            normalized.append(item.model_copy(update={"rank": item.rank or index}))
        else:
            normalized.append(RetrievedEvidence.from_record(item, rank=index))
    return normalized


def _relevance_grade(case: RagGoldCase, evidence: RetrievedEvidence) -> int:
    identifiers = _evidence_identifiers(evidence)
    if case.graded_relevance:
        return max(
            (case.graded_relevance[identifier] for identifier in identifiers if identifier in case.graded_relevance),
            default=0,
        )
    if case.relevant_chunk_ids and any(
        identifier in case.relevant_chunk_ids for identifier in identifiers
    ):
        return 1
    signals = [
        _evidence_hit(case, [evidence]),
        _metric_hit(case, [evidence]),
        _value_hit(case, [evidence]),
        _section_hit(case, [evidence]),
        _row_label_hit(case, [evidence]),
    ]
    return 1 if any(signals) else 0


def _ranked_relevance_grades(
    case: RagGoldCase,
    evidence: list[RetrievedEvidence],
) -> list[int]:
    grades: list[int] = []
    seen_explicit_judgments: set[str] = set()
    for item in evidence:
        grade = _relevance_grade(case, item)
        judgment_key = _explicit_relevance_judgment_key(case, item)
        if judgment_key and judgment_key in seen_explicit_judgments:
            grade = 0
        elif judgment_key:
            seen_explicit_judgments.add(judgment_key)
        grades.append(grade)
    return grades


def _explicit_relevance_judgment_key(
    case: RagGoldCase,
    evidence: RetrievedEvidence,
) -> str | None:
    identifiers = _evidence_identifiers(evidence)
    if case.graded_relevance:
        matches = sorted(identifier for identifier in identifiers if identifier in case.graded_relevance)
        return f"graded:{matches[0]}" if matches else None
    if case.relevant_chunk_ids:
        matches = sorted(identifier for identifier in identifiers if identifier in case.relevant_chunk_ids)
        return f"relevant:{matches[0]}" if matches else None
    return None


def _evidence_identifiers(evidence: RetrievedEvidence) -> set[str]:
    identifiers: set[str] = set()
    if evidence.chunk_id:
        identifiers.add(str(evidence.chunk_id))
    if evidence.chunk_index is not None:
        identifiers.add(str(evidence.chunk_index))
    if evidence.document_id and evidence.chunk_index is not None:
        identifiers.add(f"{evidence.document_id}:{evidence.chunk_index}")
    if evidence.document_name and evidence.chunk_index is not None:
        identifiers.add(f"{evidence.document_name}:{evidence.chunk_index}")
    return identifiers


def _evidence_hit(case: RagGoldCase, evidence: list[RetrievedEvidence]) -> bool:
    return _contains_any_text(evidence, case.expected_context_contains) or _row_label_hit(
        case,
        evidence,
    )


def _row_label_hit(case: RagGoldCase, evidence: list[RetrievedEvidence]) -> bool:
    return _contains_any_text(evidence, case.expected_row_labels)


def _metric_hit(case: RagGoldCase, evidence: list[RetrievedEvidence]) -> bool:
    terms = list(case.expected_aliases)
    if case.expected_metric:
        terms.extend(
            [
                case.expected_metric,
                case.expected_metric.replace("_", " "),
            ]
        )
    return _contains_any_text(evidence, terms)


def _value_hit(
    case: RagGoldCase,
    evidence: list[RetrievedEvidence],
    *,
    values: list[str | None] | None = None,
) -> bool:
    expected_values = values if values is not None else _case_expected_values(case)
    expected_values = [value for value in expected_values if value not in {None, ""}]
    if not expected_values:
        return False
    return any(
        contains_decimal_value(item.content, expected_value)
        for item in evidence
        for expected_value in expected_values
    )


def _section_hit(case: RagGoldCase, evidence: list[RetrievedEvidence]) -> bool:
    if not case.expected_sections:
        return False
    for item in evidence:
        haystacks = [item.section_heading or "", item.content]
        if any(_text_contains(haystack, term) for haystack in haystacks for term in case.expected_sections):
            return True
    return False


def _table_evidence_hit(case: RagGoldCase, evidence: list[RetrievedEvidence]) -> bool:
    if not case.expected_source_types:
        return False
    expected = {normalize_text(value) for value in case.expected_source_types}
    for item in evidence:
        source_type = normalize_text(item.source_type)
        if source_type and source_type in expected:
            return True
        if "table" in expected and (item.table_index is not None or "|" in item.content):
            return True
        if "deterministic_table" in expected and item.table_index is not None:
            return True
    return False


def _document_hit(case: RagGoldCase, evidence: list[RetrievedEvidence]) -> bool:
    expected_id = normalize_text(case.document_id)
    expected_name = normalize_text(case.document_name)
    for item in evidence:
        if expected_id and normalize_text(item.document_id) == expected_id:
            return True
        if expected_name and normalize_text(item.document_name) == expected_name:
            return True
    return False


def _page_hit(case: RagGoldCase, evidence: list[RetrievedEvidence]) -> bool:
    if not case.expected_pages:
        return False
    expected = set(case.expected_pages)
    return any(item.page_number in expected for item in evidence)


def _contains_any_text(evidence: list[RetrievedEvidence], terms: list[str]) -> bool:
    terms = [term for term in terms if term]
    if not terms:
        return False
    return any(_text_contains(item.content, term) for item in evidence for term in terms)


def _text_contains(text: str | None, term: str | None) -> bool:
    if not term:
        return False
    return normalize_text(term) in normalize_text(text)


def _case_expected_values(case: RagGoldCase) -> list[str]:
    values = list(case.expected_values)
    if case.expected_current_value:
        values.append(case.expected_current_value)
    if case.expected_comparative_value:
        values.append(case.expected_comparative_value)
    seen: set[str] = set()
    deduplicated: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            deduplicated.append(value)
    return deduplicated


def _failed_metrics(
    case: RagGoldCase,
    *,
    recall: bool,
    evidence_hit: bool,
    metric_hit: bool,
    value_hit: bool,
    current_value_hit: bool,
    comparative_value_hit: bool,
    section_hit: bool,
    table_hit: bool,
    document_hit: bool,
    page_hit: bool,
) -> list[str]:
    if case.unsupported_expected:
        return []
    failures: list[str] = []
    if not recall:
        failures.append("recall_at_k")
    if (case.expected_context_contains or case.expected_row_labels) and not evidence_hit:
        failures.append("evidence_hit_at_k")
    if (case.expected_metric or case.expected_aliases) and not metric_hit:
        failures.append("metric_hit_at_k")
    if _case_expected_values(case) and not value_hit:
        failures.append("value_hit_at_k")
    if case.expected_current_value and not current_value_hit:
        failures.append("current_year_value_hit_at_k")
    if case.expected_comparative_value and not comparative_value_hit:
        failures.append("comparative_year_value_hit_at_k")
    if case.expected_sections and not section_hit:
        failures.append("section_hit_at_k")
    if case.expected_source_types and not table_hit:
        failures.append("table_evidence_hit_at_k")
    if (case.document_id or case.document_name) and not document_hit:
        failures.append("document_hit_at_k")
    if case.expected_pages and not page_hit:
        failures.append("page_hit_at_k")
    return failures


def _applicable_metrics(case: RagGoldCase) -> list[str]:
    if case.unsupported_expected:
        return []
    metrics = ["recall_at_k", "document_hit_at_k"]
    if case.expected_context_contains or case.expected_row_labels:
        metrics.append("evidence_hit_at_k")
    if case.expected_metric or case.expected_aliases:
        metrics.append("metric_hit_at_k")
    if _case_expected_values(case):
        metrics.append("value_hit_at_k")
    if case.expected_current_value:
        metrics.append("current_year_value_hit_at_k")
    if case.expected_comparative_value:
        metrics.append("comparative_year_value_hit_at_k")
    if case.expected_sections:
        metrics.append("section_hit_at_k")
    if case.expected_source_types:
        metrics.append("table_evidence_hit_at_k")
    if case.expected_pages:
        metrics.append("page_hit_at_k")
    return metrics


def _ndcg_at_k(case: RagGoldCase, grades: list[int], *, top_k: int) -> float | None:
    if not grades:
        return 0.0
    dcg = _dcg(grades)
    if case.graded_relevance:
        ideal_grades = sorted(case.graded_relevance.values(), reverse=True)[:top_k]
    elif case.relevant_chunk_ids:
        ideal_grades = [1] * min(len(case.relevant_chunk_ids), top_k)
    elif any(grades):
        # Unjudged cases use deterministic signal relevance. The same observed
        # binary gains define the ideal ordering, so the score remains bounded.
        ideal_grades = sorted(grades, reverse=True)[:top_k]
    else:
        return 0.0
    ideal = _dcg(ideal_grades)
    if ideal == 0:
        return 0.0
    return dcg / ideal


def _dcg(grades: list[int]) -> float:
    return sum(
        (2**grade - 1) / math.log2(index + 2)
        for index, grade in enumerate(grades)
        if grade > 0
    )


def _breakdown_by_question_type(
    results: list[CaseEvaluationResult],
) -> dict[str, dict[str, float | int]]:
    grouped: dict[str, list[CaseEvaluationResult]] = defaultdict(list)
    for result in results:
        grouped[result.question_type].append(result)
    breakdown: dict[str, dict[str, float | int]] = {}
    for question_type, question_results in grouped.items():
        breakdown[question_type] = {
            "case_count": len(question_results),
            "recall_at_k_rate": _mean_bool(
                result.recall_at_k for result in question_results
            )
            or 0.0,
            "evidence_hit_rate_at_k": _mean_applicable(
                question_results,
                "evidence_hit_at_k",
                "evidence_hit_at_k",
            )
            or 0.0,
            "value_hit_rate_at_k": _mean_applicable(
                question_results,
                "value_hit_at_k",
                "value_hit_at_k",
            )
            or 0.0,
            "mrr": _mean_float(result.reciprocal_rank for result in question_results)
            or 0.0,
        }
    return breakdown


def _mean_bool(values: Any) -> float | None:
    materialized = list(values)
    if not materialized:
        return None
    return sum(1 for value in materialized if value) / len(materialized)


def _mean_float(values: Any) -> float | None:
    materialized = list(values)
    if not materialized:
        return None
    return sum(float(value) for value in materialized) / len(materialized)


def _mean_optional(values: Any) -> float | None:
    materialized = [float(value) for value in values if value is not None]
    if not materialized:
        return None
    return sum(materialized) / len(materialized)


def _mean_applicable(
    results: list[CaseEvaluationResult],
    attribute: str,
    metric_name: str,
) -> float | None:
    applicable = [
        bool(getattr(result, attribute))
        for result in results
        if metric_name in result.applicable_metrics
    ]
    if not applicable:
        return None
    return sum(1 for value in applicable if value) / len(applicable)


def _format_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
