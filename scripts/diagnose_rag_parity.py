from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.api.routes.chat import (  # noqa: E402
    _document_evidence_status_for_requested_metric,
    _indexed_documents_for_request,
    _resolve_query_scoped_document,
    _retrieved_context_supports_requested_metric,
)
from app.core.config import settings  # noqa: E402
from app.db.vector_store import (  # noqa: E402
    _merge_hybrid_results,
    format_context_chunk,
    search_hybrid_chunk_records,
    search_keyword_chunk_records,
    search_vector_chunk_records,
)
from app.schemas.chat import ChatRequest  # noqa: E402
from app.services.corrective_retrieval import (  # noqa: E402
    repair_financial_query,
    retrieve_with_correction,
)
from app.services.embedding_service import embed_text  # noqa: E402
from app.services.financial_intent_router import route_financial_intent  # noqa: E402
from scripts.evaluate_rag import resolve_evaluation_owner_user_id  # noqa: E402


DEFAULT_QUERY_CACHE = Path("reports/rag_eval/query_embedding_cache.json")
DEFAULT_CORRECTIVE_CACHE = Path(
    "reports/rag_eval_corrective/corrective_query_embedding_cache.json"
)
DEFAULT_EVALUATOR_CASES = Path(
    "reports/rag_eval_feature85_manual_rollback/cases.jsonl"
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Trace production retrieval with content-free metadata and no LLM generation."
        )
    )
    parser.add_argument("--owner-email")
    parser.add_argument("--owner-user-id")
    parser.add_argument("--query", required=True)
    parser.add_argument("--filename", default="")
    parser.add_argument("--document-id", default="")
    parser.add_argument("--use-user-documents", action="store_true")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--query-embedding-cache", default=str(DEFAULT_QUERY_CACHE))
    parser.add_argument(
        "--corrective-query-embedding-cache",
        default=str(DEFAULT_CORRECTIVE_CACHE),
    )
    parser.add_argument("--evaluator-cases", default=str(DEFAULT_EVALUATOR_CASES))
    parser.add_argument(
        "--live-embedding",
        action="store_true",
        help=(
            "Call the configured external embedding provider for this query. "
            "Never sends document content and never calls the LLM."
        ),
    )
    parser.add_argument(
        "--bm25-only",
        action="store_true",
        help="Run the lexical control without loading or calling an embedding provider.",
    )
    parser.add_argument("--output")
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be >= 1")
    if args.owner_email and args.owner_user_id:
        parser.error("Use either --owner-email or --owner-user-id, not both.")
    if not (args.document_id or args.filename or args.use_user_documents):
        parser.error(
            "Document retrieval requires --use-user-documents or an explicit document scope."
        )

    owner_user_id = resolve_evaluation_owner_user_id(
        owner_user_id=args.owner_user_id,
        owner_email=args.owner_email,
    )
    if not owner_user_id:
        parser.error("An owner email or user ID is required.")

    request = ChatRequest(
        question=args.query,
        filename=args.filename,
        document_id=args.document_id,
        use_user_documents=args.use_user_documents,
        top_k=args.top_k,
    )
    documents = _indexed_documents_for_request(
        owner_user_id,
        request.document_id,
        request.filename,
    )
    route = route_financial_intent(
        request.question,
        documents,
        document_id=request.document_id,
        filename=request.filename,
    )
    search_scope = {
        "filename": request.filename,
        "document_id": request.document_id or None,
        "owner_user_id": owner_user_id,
    }
    query_scoped_document = None
    chat_documents = documents
    chat_scope = dict(search_scope)
    if not request.document_id and not request.filename:
        query_scoped_document = _resolve_query_scoped_document(
            request.question,
            documents,
        )
        if query_scoped_document is not None:
            chat_documents = [query_scoped_document]
            chat_scope["filename"] = str(query_scoped_document["filename"])
            chat_scope["document_id"] = str(query_scoped_document["document_id"])
    candidate_k = max(request.top_k * 4, request.top_k)
    keyword_results = search_keyword_chunk_records(
        query=request.question,
        top_k=candidate_k,
        **search_scope,
    )
    chat_keyword_results = search_keyword_chunk_records(
        query=request.question,
        top_k=candidate_k,
        **chat_scope,
    )

    report: dict[str, Any] = {
        "query": request.question.strip(),
        "request": {
            "use_user_documents": request.use_user_documents,
            "document_id": request.document_id,
            "filename": request.filename,
            "top_k": request.top_k,
        },
        "resolved_intent": route.intent.value,
        "resolved_scope": route.scope.value,
        "resolved_owner_user_id": owner_user_id,
        "resolved_document_ids": [
            str(document["document_id"]) for document in documents
        ],
        "chat_scope_source": (
            "explicit"
            if request.document_id or request.filename
            else "query_entity"
            if query_scoped_document is not None
            else "owner_global"
        ),
        "chat_resolved_document_ids": [
            str(document["document_id"]) for document in chat_documents
        ],
        "normalized_retrieval_query": request.question.strip(),
        "bm25_candidates": _candidate_metadata(keyword_results, "keyword_rank"),
        "chat_bm25_candidates": _candidate_metadata(
            chat_keyword_results,
            "keyword_rank",
        ),
        "embedding": None,
        "vector_candidates": [],
        "rrf_candidates": [],
        "offline_evaluator_candidate_ids": _evaluator_candidate_ids(
            Path(args.evaluator_cases),
            request.question,
        ),
        "search_candidate_ids": [],
        "corrective_repaired_query": None,
        "corrective_candidates": [],
        "chat_candidate_ids": [],
        "corrective_merge": None,
        "evidence_status": "bm25_only" if args.bm25_only else None,
        "fallback_reason": None,
        "final_context_chunk_ids": [],
    }

    if args.bm25_only:
        _write_report(report, args.output)
        return 0

    cached_embedding = _cached_embedding_for_query(
        Path(args.query_embedding_cache),
        request.question,
    )
    query_embedding = embed_text(request.question) if args.live_embedding else cached_embedding
    report["embedding"] = _embedding_metadata(
        query_embedding,
        source="live" if args.live_embedding else "cache",
        cached_embedding=cached_embedding,
    )

    vector_results = search_vector_chunk_records(
        query_embedding=query_embedding,
        top_k=candidate_k,
        **search_scope,
    )
    hybrid_results = _merge_hybrid_results(
        vector_results,
        keyword_results,
        top_k=request.top_k,
        query=request.question,
    )
    production_hybrid = search_hybrid_chunk_records(
        query=request.question,
        query_embedding=query_embedding,
        top_k=request.top_k,
        **search_scope,
    )
    report["vector_candidates"] = _candidate_metadata(vector_results, "vector_rank")
    report["rrf_candidates"] = _candidate_metadata(hybrid_results, None)
    report["search_candidate_ids"] = _chunk_ids(production_hybrid)
    report["rrf_matches_production_search"] = (
        _chunk_ids(hybrid_results) == _chunk_ids(production_hybrid)
    )

    repair = repair_financial_query(request.question)

    def corrective_embedding(repaired_query: str) -> list[float]:
        if args.live_embedding:
            return embed_text(repaired_query)
        return _cached_corrective_embedding(
            Path(args.corrective_query_embedding_cache),
            request.question,
            repaired_query,
        )

    correction = retrieve_with_correction(
        query=request.question,
        query_embedding=query_embedding,
        search_fn=search_hybrid_chunk_records,
        embed_fn=corrective_embedding,
        filename=str(chat_scope["filename"]),
        top_k=request.top_k,
        owner_user_id=owner_user_id,
        document_id=chat_scope["document_id"],
        fallback_to_initial_on_correction_error=True,
    )
    report["corrective_repaired_query"] = (
        repair.repaired_query if repair.repair_applied else None
    )
    report["corrective_candidates"] = _candidate_metadata(
        correction.corrective_results,
        None,
    )
    report["chat_candidate_ids"] = _chunk_ids(correction.results)
    report["corrective_merge"] = {
        "triggered": correction.diagnostics.correction_triggered,
        "initial_candidate_ids": _chunk_ids(correction.initial_results),
        "final_candidate_ids": _chunk_ids(correction.results),
        "initial_validation": correction.initial_validation.evidence_level,
        "initial_reason": correction.initial_validation.reason,
        "final_validation": correction.final_validation.evidence_level,
        "final_reason": correction.final_validation.reason,
        "should_answer": correction.final_validation.should_answer,
    }

    requested_metric_status = _document_evidence_status_for_requested_metric(
        request.question,
        chat_documents,
        explicit_document_scope=bool(request.document_id or request.filename),
    )
    context_chunks = [format_context_chunk(result) for result in correction.results]
    metric_supported = (
        requested_metric_status is None
        or _retrieved_context_supports_requested_metric(
            context_chunks,
            requested_metric_status.requested_metric or "",
        )
    )
    final_ids = _chunk_ids(correction.results) if metric_supported else []
    report["evidence_status"] = (
        requested_metric_status.status.value
        if requested_metric_status is not None
        else correction.final_validation.evidence_level
    )
    report["fallback_reason"] = (
        None
        if final_ids and correction.final_validation.should_answer
        else "post_retrieval_metric_gate"
        if not metric_supported
        else correction.final_validation.reason
    )
    report["final_context_chunk_ids"] = final_ids
    _write_report(report, args.output)
    return 0


def _candidate_metadata(records: list[dict], rank_key: str | None) -> list[dict]:
    return [
        {
            "chunk_id": _chunk_id(record),
            "rank": record.get(rank_key) if rank_key else index,
            "document_id": record.get("document_id"),
            "chunk_index": record.get("chunk_index"),
            "page_number": record.get("page_number"),
            "source_type": record.get("source_type"),
            "table_index": record.get("table_index"),
        }
        for index, record in enumerate(records, start=1)
    ]


def _chunk_id(record: dict) -> str:
    if record.get("id") is not None:
        return str(record["id"])
    return f"{record.get('document_id') or 'unknown'}:{record.get('chunk_index', 'unknown')}"


def _chunk_ids(records: list[dict]) -> list[str]:
    return [_chunk_id(record) for record in records]


def _cached_embedding_for_query(path: Path, query: str) -> list[float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    matches = [
        entry["embedding"]
        for entry in payload.get("entries", [])
        if entry.get("question") == query
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one cached embedding for the exact query, found {len(matches)}."
        )
    return [float(value) for value in matches[0]]


def _cached_corrective_embedding(
    path: Path,
    query: str,
    repaired_query: str,
) -> list[float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    matches = [
        entry["embedding"]
        for entry in payload.get("entries", [])
        if entry.get("original_question") == query
        and entry.get("repaired_query") == repaired_query
    ]
    if len(matches) != 1:
        raise RuntimeError(
            "Expected one cached corrective embedding for the exact query and repair, "
            f"found {len(matches)}."
        )
    return [float(value) for value in matches[0]]


def _embedding_metadata(
    embedding: list[float],
    *,
    source: str,
    cached_embedding: list[float],
) -> dict:
    finite = all(math.isfinite(float(value)) for value in embedding)
    metadata = {
        "source": source,
        "provider": settings.EMBEDDING_PROVIDER,
        "model": settings.embedding_model_id,
        "revision": "not_pinned_or_persisted",
        "configured_dimension": settings.embedding_dimension,
        "dimension": len(embedding),
        "finite": finite,
        "l2_norm": round(_l2_norm(embedding), 8),
    }
    if source == "live":
        metadata["cached_live_cosine"] = round(
            _cosine_similarity(cached_embedding, embedding),
            8,
        )
    return metadata


def _l2_norm(values: list[float]) -> float:
    return math.sqrt(sum(float(value) * float(value) for value in values))


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        return 0.0
    denominator = _l2_norm(left) * _l2_norm(right)
    if not denominator:
        return 0.0
    return sum(float(a) * float(b) for a, b in zip(left, right)) / denominator


def _evaluator_candidate_ids(path: Path, query: str) -> list[str]:
    if not path.exists():
        return []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        case = json.loads(line)
        if case.get("question") == query:
            return [str(value) for value in case.get("retrieved_chunk_ids", [])]
    return []


def _write_report(report: dict, output: str | None) -> None:
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if output:
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(f"{rendered}\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    raise SystemExit(main())
