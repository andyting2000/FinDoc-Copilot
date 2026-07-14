import json
import logging
import re
import inspect
from dataclasses import dataclass
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from app.core.config import RAG_PIPELINE_IMPLEMENTATION
from app.schemas.chat import (
    ChatRequest,
    ChatSessionListResponse,
    ExtractRequest,
    ClearHistoryRequest,
)
from app.services.embedding_service import embed_text
from app.db.extraction_store import get_extraction
from app.db.document_store import list_documents
from app.db.vector_store import format_context_chunk, search_hybrid_chunk_records
from app.services.llm_service import (
    GenerationDiagnostics,
    extract_financial_json,
    stream_answer,
)
from app.services.retrieval_validation import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    RetrievalEvidenceLevel,
    validate_retrieval,
)
from app.services.corrective_retrieval import retrieve_with_correction
from app.services.financial_analysis import (
    SUPPORTED_ANALYSIS_METRICS,
    build_financial_analysis,
    format_analysis_markdown_tables,
)
from app.services.financial_intent_router import (
    FinancialIntent,
    route_financial_intent,
)
from app.services.document_evidence_status import (
    DocumentEvidenceStatus,
    DocumentEvidenceStatusType,
)
from app.services.observability import log_event
from app.services.memory_service import (
    add_memory,
    extract_memory_candidate,
    format_memory_context,
    recall_memories,
)
from app.services.session_service import (
    INTERRUPTED_MESSAGE,
    get_history,
    finish_generation,
    mark_generation_interrupted,
    start_generation,
    clear_history,
    list_sessions,
)
from app.services.auth_service import AuthContext, require_normal_user

router = APIRouter()
logger = logging.getLogger(__name__)


DOCUMENT_REFERENCE_RE = re.compile(
    r"\b(document|pdf|report|filing|uploaded|selected|attached|10-k|10-q|annual report|quarterly report)\b",
    re.IGNORECASE,
)
SUMMARY_REQUEST_RE = re.compile(r"\b(summarize|summary|overview)\b", re.IGNORECASE)
DOCUMENT_METRIC_RE = re.compile(
    r"\b(revenue|sales|turnover|net income|operating income|profit|loss|profit before tax|profit before taxation|total assets|assets|total liabilities|liabilities|cash|cash equivalents|bank balances|equity|eps|earnings per share|other payables|payables|accruals|director|directors)\b",
    re.IGNORECASE,
)
DOCUMENT_VALUE_QUESTION_RE = re.compile(
    r"\b(what|how much|show|tell me|give me|find)\b.*\b(is|are|was|were|reported|amount|value|total)\b",
    re.IGNORECASE,
)
DOCUMENT_COMPARATIVE_RE = re.compile(
    r"\b(change|changed|compare|compared|increase|increased|decrease|decreased)\b|"
    r"\bfrom\s+20\d{2}\s+to\s+20\d{2}\b",
    re.IGNORECASE,
)
BROAD_COMPANY_FINANCE_RE = re.compile(
    r"\b(how did|how has|explain|describe).*\b(company|financial|position|perform|performance)\b|"
    r"\b(company|financial).*\b(perform|performance|position)\b",
    re.IGNORECASE,
)
REQUESTED_METRIC_YEAR_RE = re.compile(
    r"(?i)\b(?:what|how much|show|tell me|give me|find)\s+"
    r"(?:was|were|is|are)\s+(?P<metric>.+?)\s+(?:in|for)\s+(?P<year>20\d{2})\b"
)
SUPPORTED_REQUESTED_METRIC_RE = re.compile(
    r"^(?:total\s+)?(?:revenue|sales|turnover|assets|liabilities)|"
    r"^(?:profit(?: before (?:tax|taxation))?|loss(?: before (?:tax|taxation))?|"
    r"cash(?: and (?:bank balances|cash equivalents))?|bank balances?|equity|"
    r"(?:trade and )?other payables|payables|accruals|earnings per share|eps|"
    r"amount due to directors?)$",
    re.IGNORECASE,
)
ENTITY_HINT_STOPWORDS = {
    "assets",
    "before",
    "cash",
    "company",
    "compare",
    "ebit",
    "ebitda",
    "equity",
    "liabilities",
    "loss",
    "profit",
    "revenue",
    "tax",
    "taxation",
    "turnover",
    "what",
}
DOCUMENT_IDENTITY_STOPWORDS = {
    "agensi",
    "annual",
    "berhad",
    "bhd",
    "company",
    "financial",
    "limited",
    "ltd",
    "other",
    "pdf",
    "pekerjaan",
    "plc",
    "report",
    "sdn",
    "statements",
}

@dataclass(frozen=True)
class RetrievedContext:
    chunks: list[str]
    context_status: str = "strong"
    document_ids: tuple[str, ...] = ()
    chunk_ids: tuple[str, ...] = ()
    evidence_metadata: tuple[dict, ...] = ()
    initial_candidate_count: int = 0


class RetrievalFallback(Exception):
    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


def _sse_json_event(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def retrieve_context(
    query: str,
    filename: str,
    top_k: int,
    owner_user_id: str,
    document_id: str = "",
    allow_partial: bool = False,
    return_status: bool = False,
    evidence_preference: str | None = None,
) -> list[str] | RetrievedContext:
    log_event(
        logger,
        "retrieval.config",
        logging.DEBUG,
        rag_pipeline_mode=RAG_PIPELINE_IMPLEMENTATION,
        corrective_enabled=True,
    )
    retrieval_top_k = min(top_k * 2, 20) if evidence_preference == "note_table" else top_k
    query_embedding = embed_text(query)
    if query_embedding is None:
        raise HTTPException(
            status_code=502, detail="Embedding service failed.")
    correction = retrieve_with_correction(
        query=query,
        query_embedding=query_embedding,
        search_fn=search_hybrid_chunk_records,
        embed_fn=embed_text,
        filename=filename,
        top_k=retrieval_top_k,
        owner_user_id=owner_user_id,
        document_id=document_id or None,
        fallback_to_initial_on_correction_error=True,
    )
    results = correction.results
    validation = correction.final_validation
    initial_candidate_count = correction.diagnostics.initial_result_count

    if evidence_preference == "note_table":
        results = _prioritize_note_table_evidence(query, results, top_k)
        validation = validate_retrieval(query, results)

    if not results:
        detail = f"No content found for '{filename}'." if filename else "No PDF content found."
        raise HTTPException(status_code=404, detail=detail)

    if correction.diagnostics.correction_triggered:
        log_event(
            logger,
            "retrieval.corrective_retry",
            logging.INFO,
            correction_reason=correction.diagnostics.correction_reason,
            detected_intent=list(correction.diagnostics.detected_intent),
            expansion_terms=list(correction.diagnostics.expansion_terms),
            initial_validation_reason=correction.diagnostics.initial_validation_reason,
            final_validation_reason=correction.diagnostics.final_validation_reason,
            initial_result_count=correction.diagnostics.initial_result_count,
            corrective_result_count=correction.diagnostics.corrective_result_count,
            merged_result_count=correction.diagnostics.merged_result_count,
            final_status=correction.diagnostics.final_status,
            filename=filename,
            document_id=document_id,
        )
    if not validation.should_answer:
        if allow_partial and validation.evidence_level == RetrievalEvidenceLevel.USABLE_PARTIAL.value:
            log_event(
                logger,
                "retrieval.accepted_partial",
                logging.INFO,
                reason=validation.reason,
                assessment_level=validation.evidence_level,
                detected_query_type=validation.detected_query_type,
                should_answer=validation.should_answer,
                should_retry=validation.should_retry,
                should_abstain=validation.should_abstain,
                query_coverage=round(validation.query_coverage, 3),
                concept_coverage=round(validation.concept_coverage, 3),
                best_vector_score=round(validation.best_vector_score, 3),
                best_hybrid_score=round(validation.best_hybrid_score, 3),
                matched_result_count=validation.matched_result_count,
                concept_overlap_count=validation.concept_overlap_count,
                result_count=len(results),
                filename=filename,
                document_id=document_id,
            )
            chunks = [format_context_chunk(result) for result in results]
            document_ids = _document_ids_from_results(results)
            return (
                RetrievedContext(
                    chunks=chunks,
                    context_status="partial",
                    document_ids=document_ids,
                    chunk_ids=_chunk_ids_from_results(results),
                    evidence_metadata=_evidence_metadata_from_results(results),
                    initial_candidate_count=initial_candidate_count,
                )
                if return_status
                else chunks
            )
        log_event(
            logger,
            "retrieval.blocked",
            reason=validation.reason,
            assessment_level=validation.evidence_level,
            detected_query_type=validation.detected_query_type,
            should_answer=validation.should_answer,
            should_retry=validation.should_retry,
            should_abstain=validation.should_abstain,
            query_coverage=round(validation.query_coverage, 3),
            concept_coverage=round(validation.concept_coverage, 3),
            best_vector_score=round(validation.best_vector_score, 3),
            best_hybrid_score=round(validation.best_hybrid_score, 3),
            matched_result_count=validation.matched_result_count,
            concept_overlap_count=validation.concept_overlap_count,
            result_count=len(results),
            filename=filename,
            document_id=document_id,
        )
        raise RetrievalFallback(INSUFFICIENT_EVIDENCE_MESSAGE)
    log_event(
        logger,
        "retrieval.accepted",
        logging.DEBUG,
        reason=validation.reason,
        assessment_level=validation.evidence_level,
        detected_query_type=validation.detected_query_type,
        should_answer=validation.should_answer,
        should_retry=validation.should_retry,
        should_abstain=validation.should_abstain,
        query_coverage=round(validation.query_coverage, 3),
        concept_coverage=round(validation.concept_coverage, 3),
        best_vector_score=round(validation.best_vector_score, 3),
        best_hybrid_score=round(validation.best_hybrid_score, 3),
        matched_result_count=validation.matched_result_count,
        concept_overlap_count=validation.concept_overlap_count,
        result_count=len(results),
        filename=filename,
        document_id=document_id,
    )

    chunks = [format_context_chunk(result) for result in results]
    document_ids = _document_ids_from_results(results)
    context_status = (
        "partial"
        if validation.evidence_level == RetrievalEvidenceLevel.USABLE_PARTIAL.value
        else "strong"
    )
    return (
        RetrievedContext(
            chunks=chunks,
            context_status=context_status,
            document_ids=document_ids,
            chunk_ids=_chunk_ids_from_results(results),
            evidence_metadata=_evidence_metadata_from_results(results),
            initial_candidate_count=initial_candidate_count,
        )
        if return_status
        else chunks
    )


def _question_needs_document_context(request: ChatRequest, financial_route=None) -> bool:
    if request.document_id or request.filename:
        return True
    if not request.use_user_documents:
        return False
    if financial_route is not None and financial_route.intent != FinancialIntent.GENERAL:
        return True

    question = request.question.strip()
    if _requested_metric_and_year(question) is not None:
        return True
    if DOCUMENT_REFERENCE_RE.search(question) or SUMMARY_REQUEST_RE.search(question):
        return True
    if BROAD_COMPANY_FINANCE_RE.search(question):
        return True
    if DOCUMENT_METRIC_RE.search(question) and (
        DOCUMENT_VALUE_QUESTION_RE.search(question)
        or DOCUMENT_COMPARATIVE_RE.search(question)
    ):
        return True
    return False


def _requested_metric_and_year(question: str) -> tuple[str, str] | None:
    match = REQUESTED_METRIC_YEAR_RE.search(question)
    if match is None:
        return None
    metric = re.sub(r"\s+", " ", match.group("metric")).strip(" ?.,:;")
    year = match.group("year")
    return (metric, year) if metric else None


def _document_evidence_status_for_requested_metric(
    question: str,
    indexed_documents: list[dict],
    explicit_document_scope: bool = False,
) -> DocumentEvidenceStatus | None:
    requested = _requested_metric_and_year(question)
    if not indexed_documents or requested is None:
        return None
    metric, year = requested
    supported_metric = _supported_metric_with_optional_entity(
        metric,
        indexed_documents,
    )
    if supported_metric is not None:
        return None
    entity_metric = _split_document_entity_and_metric(metric, indexed_documents)
    if entity_metric is not None:
        matched_document, requested_metric = entity_metric
        if requested_metric:
            return DocumentEvidenceStatus(
                status=DocumentEvidenceStatusType.REQUESTED_METRIC_NOT_FOUND,
                requested_metric=requested_metric,
                requested_year=year,
                indexed_document_count=len(indexed_documents),
                searched_document_ids=(str(matched_document["document_id"]),),
                searched_scope=(
                    "selected_uploaded_document"
                    if explicit_document_scope
                    else "matching_indexed_document"
                ),
                explicit_document_scope=explicit_document_scope,
            )
    matched_documents = _documents_matching_entity(metric, indexed_documents)
    searched_document_ids = tuple(
        str(document["document_id"]) for document in indexed_documents
    )
    if matched_documents and not _is_supported_requested_metric(metric):
        return DocumentEvidenceStatus(
            status=DocumentEvidenceStatusType.METRIC_CLARIFICATION_NEEDED,
            requested_year=year,
            indexed_document_count=len(indexed_documents),
            searched_document_ids=tuple(
                str(document["document_id"]) for document in matched_documents
            ),
            searched_scope="selected_uploaded_document" if explicit_document_scope else "matching_indexed_document",
            explicit_document_scope=explicit_document_scope,
            entity_reference=metric,
        )
    return DocumentEvidenceStatus(
        status=DocumentEvidenceStatusType.REQUESTED_METRIC_NOT_FOUND,
        requested_metric=metric,
        requested_year=year,
        indexed_document_count=len(indexed_documents),
        searched_document_ids=searched_document_ids,
        searched_scope="selected_uploaded_document" if explicit_document_scope else "all_indexed_documents",
        explicit_document_scope=explicit_document_scope,
    )


def _document_evidence_status_for_route(
    financial_route,
    indexed_documents: list[dict],
    *,
    explicit_document_scope: bool,
) -> DocumentEvidenceStatus | None:
    if not indexed_documents:
        return None
    document_ids = tuple(
        str(document["document_id"]) for document in indexed_documents
    )
    searched_scope = (
        "selected_uploaded_document"
        if explicit_document_scope
        else "matching_indexed_document"
        if len(indexed_documents) == 1
        else "all_indexed_documents"
    )
    requested_year = (
        financial_route.requested_years[0]
        if financial_route.requested_years
        else None
    )
    if financial_route.intent == FinancialIntent.UNSUPPORTED_METRIC:
        return DocumentEvidenceStatus(
            status=DocumentEvidenceStatusType.REQUESTED_METRIC_NOT_FOUND,
            requested_metric=financial_route.metric,
            requested_year=requested_year,
            indexed_document_count=len(indexed_documents),
            searched_document_ids=document_ids,
            searched_scope=searched_scope,
            explicit_document_scope=explicit_document_scope,
        )
    if financial_route.intent == FinancialIntent.METRIC_CLARIFICATION:
        return DocumentEvidenceStatus(
            status=DocumentEvidenceStatusType.METRIC_CLARIFICATION_NEEDED,
            requested_year=requested_year,
            indexed_document_count=len(indexed_documents),
            searched_document_ids=document_ids,
            searched_scope=searched_scope,
            explicit_document_scope=explicit_document_scope,
        )
    if financial_route.intent == FinancialIntent.DOCUMENT_CLARIFICATION:
        return DocumentEvidenceStatus(
            status=DocumentEvidenceStatusType.DOCUMENT_CLARIFICATION_NEEDED,
            indexed_document_count=len(indexed_documents),
            searched_document_ids=document_ids,
            searched_scope="all_indexed_documents",
            explicit_document_scope=False,
        )
    return None


def _is_supported_requested_metric(metric: str) -> bool:
    return SUPPORTED_REQUESTED_METRIC_RE.fullmatch(metric.strip()) is not None


def _supported_metric_with_optional_entity(
    metric: str,
    indexed_documents: list[dict],
) -> str | None:
    normalized_metric = re.sub(r"\s+", " ", metric).strip()
    if _is_supported_requested_metric(normalized_metric):
        return normalized_metric

    parts = normalized_metric.split(" ")
    for split_index in range(1, len(parts)):
        entity = " ".join(parts[:split_index])
        candidate = " ".join(parts[split_index:])
        if (
            _is_supported_requested_metric(candidate)
            and _documents_matching_entity(entity, indexed_documents)
        ):
            return candidate
    return None


def _split_document_entity_and_metric(
    metric: str,
    indexed_documents: list[dict],
) -> tuple[dict, str] | None:
    matches = []
    for document in indexed_documents:
        identity_tokens = _document_identity_tokens(document)
        if not identity_tokens:
            continue
        identity_pattern = r"[\s-]+".join(
            re.escape(token) for token in identity_tokens
        )
        match = re.match(
            rf"^\s*{identity_pattern}(?:\s+|$)",
            metric,
            re.IGNORECASE,
        )
        if match is not None:
            matches.append((document, metric[match.end():].strip()))
    return matches[0] if len(matches) == 1 else None


def _document_identity_tokens(document: dict) -> list[str]:
    return [
        token
        for token in re.findall(
            r"[a-z0-9]+",
            str(document.get("filename") or "").casefold(),
        )
        if token not in DOCUMENT_IDENTITY_STOPWORDS
    ]


def _documents_matching_entity(metric: str, indexed_documents: list[dict]) -> list[dict]:
    tokens = [token for token in re.findall(r"[A-Za-z0-9]+", metric.casefold()) if len(token) >= 3]
    if not tokens:
        return []
    return [
        document
        for document in indexed_documents
        if all(token in str(document.get("filename") or "").casefold() for token in tokens)
    ]


def _resolve_query_scoped_document(
    question: str,
    indexed_documents: list[dict],
) -> dict | None:
    question_tokens = set(re.findall(r"[a-z0-9]+", question.casefold()))
    matches = []
    for document in indexed_documents:
        filename_tokens = _document_identity_tokens(document)
        matched_tokens = [token for token in filename_tokens if token in question_tokens]
        if not matched_tokens or not any(len(token) >= 4 for token in matched_tokens):
            continue
        matches.append(
            (
                int(len(matched_tokens) == len(filename_tokens)),
                len(matched_tokens),
                sum(len(token) for token in matched_tokens),
                document,
            )
        )
    if not matches:
        return None
    best_score = max(match[:3] for match in matches)
    best_matches = [match[3] for match in matches if match[:3] == best_score]
    return best_matches[0] if len(best_matches) == 1 else None


def _retrieved_context_supports_requested_metric(
    context_chunks: list[str],
    requested_metric: str,
) -> bool:
    normalized_metric = re.sub(r"\s+", " ", requested_metric.casefold()).strip()
    if not normalized_metric:
        return False
    pattern = re.compile(rf"(?<![a-z0-9]){re.escape(normalized_metric)}(?![a-z0-9])")
    return any(pattern.search(chunk.casefold()) for chunk in context_chunks)


def _safe_document_evidence_fallback(status: DocumentEvidenceStatus) -> str:
    if status.status == DocumentEvidenceStatusType.METRIC_CLARIFICATION_NEEDED:
        return "Please specify which financial metric you want to review in the indexed document."
    if status.status == DocumentEvidenceStatusType.DOCUMENT_CLARIFICATION_NEEDED:
        return "Please specify which indexed company or document you want me to analyze."
    metric = status.requested_metric or "requested metric"
    period = f" for {status.requested_year}" if status.requested_year else ""
    return (
        f"I searched the uploaded document context but could not find a reported {metric} "
        f"figure{period}. No value was inferred, calculated, or substituted."
    )


def _document_ids_from_results(results: list[dict]) -> tuple[str, ...]:
    document_ids = {
        str(result.get("document_id")).strip()
        for result in results
        if result.get("document_id")
    }
    return tuple(sorted(document_id for document_id in document_ids if document_id))


def _chunk_ids_from_results(results: list[dict]) -> tuple[str, ...]:
    chunk_ids = []
    for result in results:
        if result.get("id") is not None:
            chunk_ids.append(str(result["id"]))
        elif result.get("document_id") and result.get("chunk_index") is not None:
            chunk_ids.append(
                f"{result['document_id']}:{result['chunk_index']}"
            )
    return tuple(chunk_ids)


def _evidence_metadata_from_results(results: list[dict]) -> tuple[dict, ...]:
    return tuple(
        {
            "chunk_id": chunk_id,
            "document_id": result.get("document_id"),
            "filename": result.get("filename"),
            "chunk_index": result.get("chunk_index"),
            "page_number": result.get("page_number"),
            "source_type": result.get("source_type"),
            "table_index": result.get("table_index"),
        }
        for result, chunk_id in zip(results, _chunk_ids_from_results(results))
    )


def _prioritize_note_table_evidence(
    query: str,
    results: list[dict],
    top_k: int,
) -> list[dict]:
    query_lower = query.casefold()
    target_stems = tuple(
        stem
        for stem in (
            "accrual",
            "director",
            "inventory",
            "payable",
            "receivable",
        )
        if stem in query_lower
    )

    def priority(index_and_result: tuple[int, dict]) -> tuple[int, int, int, int]:
        index, result = index_and_result
        content = str(result.get("content") or "").casefold()
        table_evidence = int(
            str(result.get("source_type") or "").casefold() == "table"
            or result.get("table_index") is not None
        )
        metric_match = int(
            not target_stems or any(stem in content for stem in target_stems)
        )
        numeric_evidence = int(bool(re.search(r"\(?-?\d[\d,]*(?:\.\d+)?\)?", content)))
        return (table_evidence * metric_match, metric_match, table_evidence + numeric_evidence, -index)

    prioritized = sorted(enumerate(results), key=priority, reverse=True)
    return [result for _, result in prioritized[:top_k]]


def _analysis_evidence_metadata(analysis) -> tuple[dict, ...]:
    metadata = []
    seen = set()
    for document in analysis.documents:
        evidence_values = list(document.metric_changes) + list(
            getattr(document, "partial_metric_values", [])
        )
        for value in evidence_values:
            if value.source_chunk is None:
                continue
            chunk_id = f"{document.document_id}:{value.source_chunk}"
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            metadata.append(
                {
                    "chunk_id": chunk_id,
                    "document_id": document.document_id,
                    "filename": document.filename,
                    "chunk_index": value.source_chunk,
                    "page_number": value.source_page,
                    "source_type": "financial_analysis",
                    "table_index": value.source_table_index,
                }
            )
    return tuple(metadata)


def _should_infer_sole_document_scope(
    request: ChatRequest,
    indexed_documents: list[dict],
    financial_route,
    query_scoped_document: dict | None,
) -> bool:
    if (
        not request.use_user_documents
        or request.document_id
        or request.filename
        or query_scoped_document is not None
        or len(indexed_documents) != 1
        or financial_route.intent == FinancialIntent.GENERAL
    ):
        return False
    return not _has_conflicting_entity_reference(
        request.question,
        indexed_documents[0],
    )


def _has_conflicting_entity_reference(question: str, document: dict) -> bool:
    identity_tokens = set(_document_identity_tokens(document))
    uppercase_tokens = {
        token.casefold()
        for token in re.findall(r"\b[A-Z][A-Z0-9-]{3,}\b", question)
    }
    title_phrase_tokens = {
        token.casefold()
        for phrase in re.findall(
            r"\b[A-Z][a-zA-Z0-9-]{2,}(?:\s+[A-Z][a-zA-Z0-9-]{2,})+\b",
            question,
        )
        for token in phrase.split()
    }
    candidates = {
        token.strip("-")
        for token in uppercase_tokens | title_phrase_tokens
        if token.strip("-") not in ENTITY_HINT_STOPWORDS
    }
    return bool(candidates) and candidates.isdisjoint(identity_tokens)


def _indexed_documents_for_request(
    owner_user_id: str,
    document_id: str,
    filename: str,
) -> list[dict]:
    indexed_documents = [
        document
        for document in list_documents(owner_user_id)
        if document.get("status") == "indexed"
    ]
    if document_id:
        return [
            document
            for document in indexed_documents
            if document.get("document_id") == document_id
        ]
    if filename:
        return [
            document
            for document in indexed_documents
            if document.get("filename") == filename
        ]
    return indexed_documents


def _resolve_financial_metadata(
    owner_user_id: str,
    document_ids: tuple[str, ...],
) -> dict[str, str | None]:
    if not document_ids:
        return {"currency": None, "unit_scale": None}

    currencies: set[str] = set()
    unit_scales: set[str] = set()
    for document_id in document_ids:
        try:
            extraction = get_extraction(document_id, owner_user_id)
        except Exception as exc:
            log_event(
                logger,
                "chat.extraction_metadata_lookup_failed",
                logging.WARNING,
                user_id=owner_user_id,
                document_id=document_id,
                reason=str(exc),
            )
            continue

        data = extraction.get("data") if extraction else None
        if not isinstance(data, dict):
            continue
        currency = _clean_metadata_value(data.get("currency"))
        unit_scale = _clean_metadata_value(data.get("unit_scale"))
        if currency:
            currencies.add(currency)
        if unit_scale:
            unit_scales.add(unit_scale)

    return {
        "currency": next(iter(currencies)) if len(currencies) == 1 else None,
        "unit_scale": next(iter(unit_scales)) if len(unit_scales) == 1 else None,
    }


def _clean_metadata_value(value) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned or None


def _stream_answer_with_memory(
    context_chunks: list[str],
    question: str,
    history: list[dict],
    memory_context: list[str],
    context_status: str = "strong",
    financial_metadata: dict[str, str | None] | None = None,
    document_evidence_status: DocumentEvidenceStatus | None = None,
    bounded_financial_analysis: bool = False,
):
    signature = inspect.signature(stream_answer)
    optional_values = {
        "memory_context": memory_context,
        "context_status": context_status,
        "financial_metadata": financial_metadata,
        "document_evidence_status": document_evidence_status,
        "bounded_financial_analysis": bounded_financial_analysis,
    }
    accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    kwargs = {
        name: value
        for name, value in optional_values.items()
        if accepts_kwargs or name in signature.parameters
    }
    return stream_answer(context_chunks, question, history, **kwargs)


def _recall_memory_context(user_id: str, question: str) -> list[str]:
    try:
        result = recall_memories(user_id, question)
    except Exception as exc:
        log_event(
            logger,
            "memory.lookup_failed",
            logging.WARNING,
            user_id=user_id,
            reason=str(exc),
        )
        return []

    if result.failed:
        log_event(
            logger,
            "memory.lookup_failed",
            logging.WARNING,
            user_id=user_id,
            backend=result.backend,
            reason=result.error_message,
        )
        return []

    memories = format_memory_context(result.memories)
    if memories:
        log_event(
            logger,
            "memory.recalled",
            logging.DEBUG,
            user_id=user_id,
            backend=result.backend,
            memory_count=len(memories),
        )
    return memories


def _store_memory_candidate(user_id: str, question: str, answer: str) -> None:
    candidate = extract_memory_candidate(question, answer)
    if not candidate:
        return

    try:
        add_memory(user_id, candidate)
        log_event(
            logger,
            "memory.stored",
            logging.DEBUG,
            user_id=user_id,
        )
    except Exception as exc:
        log_event(
            logger,
            "memory.store_failed",
            logging.WARNING,
            user_id=user_id,
            reason=str(exc),
        )


def _generation_diagnostic_fields(
    diagnostics: GenerationDiagnostics | None,
    *,
    output_character_count: int,
    stream_token_event_count: int,
    persisted_content_length: int | None,
    persistence_matches: bool | None,
    timeout: bool = False,
    error: bool = False,
    disconnect: bool = False,
    completion_status_override: str | None = None,
    finish_reason_override: str | None = None,
) -> dict:
    return {
        "prompt_character_count": (
            diagnostics.prompt_character_count if diagnostics is not None else None
        ),
        "prompt_token_estimate": (
            diagnostics.prompt_token_estimate if diagnostics is not None else None
        ),
        "output_token_limit": (
            diagnostics.output_token_limit if diagnostics is not None else None
        ),
        "provider_stream_event_count": (
            diagnostics.stream_event_count if diagnostics is not None else None
        ),
        "stream_token_event_count": stream_token_event_count,
        "generated_token_count": (
            diagnostics.generated_token_count if diagnostics is not None else None
        ),
        "generated_token_count_source": (
            diagnostics.generated_token_count_source if diagnostics is not None else None
        ),
        "provider_finish_reason": (
            finish_reason_override
            or (diagnostics.finish_reason if diagnostics is not None else "unavailable")
        ),
        "completion_status": (
            completion_status_override
            or (diagnostics.completion_status if diagnostics is not None else "completed")
        ),
        "accumulated_output_character_count": output_character_count,
        "persisted_assistant_message_character_count": persisted_content_length,
        "persistence_matches_accumulated_output": persistence_matches,
        "timeout": timeout,
        "error": error,
        "disconnect": disconnect,
    }


def _persist_interrupted_content(
    request: ChatRequest,
    owner_user_id: str,
    partial_answer: str,
) -> str:
    if request.session_id:
        return mark_generation_interrupted(
            request.session_id,
            owner_user_id,
            partial_answer,
            request.document_id,
            request.filename,
        )
    partial = partial_answer.strip()
    return f"{partial}\n\n{INTERRUPTED_MESSAGE}" if partial else INTERRUPTED_MESSAGE


def _persist_completed_content(
    request: ChatRequest,
    owner_user_id: str,
    answer_text: str,
) -> tuple[str, bool]:
    if not request.session_id:
        return answer_text, True
    finish_generation(
        request.session_id,
        owner_user_id,
        answer_text,
        request.document_id,
        request.filename,
    )
    history = get_history(request.session_id, owner_user_id)
    persisted = next(
        (
            str(message.get("content") or "")
            for message in reversed(history)
            if message.get("role") == "assistant"
        ),
        "",
    )
    return persisted, persisted == answer_text


def _has_incomplete_markdown(content: str) -> bool:
    lines = content.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if sum(line.lstrip().startswith("```") for line in lines) % 2:
        return True
    return any(
        line.lstrip().startswith("|") and not line.rstrip().endswith("|")
        for line in lines
        if line.strip()
    )


def _complete_bounded_analysis_fallback(analysis_tables: str) -> str:
    return (
        f"{analysis_tables.rstrip()}\n\n"
        "Interpretation: The deterministic tables above contain the supported "
        "per-company comparison. Metrics without comparable evidence remain "
        "unavailable, and no overall company winner is asserted."
    )


def _is_timeout_error(exc: Exception) -> bool:
    lowered = str(exc).casefold()
    return isinstance(exc, TimeoutError) or "timed out" in lowered or "timeout" in lowered


@router.post("/stream")
def chat_stream(
    request: ChatRequest,
    auth: AuthContext = Depends(require_normal_user),
):
    if not request.question.strip():
        raise HTTPException(
            status_code=400, detail="Question cannot be empty.")

    full_answer = []
    previous_history = (
        get_history(request.session_id, auth.user.user_id)
        if request.session_id
        else []
    )
    if request.session_id:
        start_generation(
            request.session_id,
            auth.user.user_id,
            request.question,
            request.document_id,
            request.filename,
        )
    log_event(
        logger,
        "chat.stream_started",
        user_id=auth.user.user_id,
        session_id=request.session_id,
        has_document_context=bool(
            request.document_id or request.filename or request.use_user_documents
        ),
    )

    def event_generator():
        generation_called = False
        analysis_log_fields: dict = {}
        analysis_tables = ""
        indexed_documents: list[dict] = []
        document_evidence_status: DocumentEvidenceStatus | None = None
        orchestration_route = "general_llm"
        deterministic_analysis_called = False
        generic_retrieval_called = False
        unsupported_guard_called = False
        initial_candidate_count = 0
        orchestration_fallback_reason = None
        available_metrics_by_document: dict[str, list[str]] = {}
        unavailable_metrics_by_document: dict[str, list[str]] = {}
        generation_diagnostics: GenerationDiagnostics | None = None
        stream_token_event_count = 0
        try:
            yield _sse_json_event({
                "type": "status",
                "message": "Preparing response...",
            })
            has_document_context = bool(
                request.document_id
                or request.filename
                or request.use_user_documents
            )
            indexed_documents = (
                _indexed_documents_for_request(
                    auth.user.user_id,
                    request.document_id,
                    request.filename,
                )
                if has_document_context
                else []
            )
            retrieval_document_id = request.document_id
            retrieval_filename = request.filename
            retrieval_documents = indexed_documents
            query_scoped_document = None
            if not retrieval_document_id and not retrieval_filename:
                query_scoped_document = _resolve_query_scoped_document(
                    request.question,
                    indexed_documents,
                )
                if query_scoped_document is not None:
                    retrieval_document_id = str(
                        query_scoped_document["document_id"]
                    )
                    retrieval_filename = str(query_scoped_document["filename"])
                    retrieval_documents = [query_scoped_document]
            financial_route = route_financial_intent(
                request.question,
                retrieval_documents,
                document_id=request.document_id,
                filename=request.filename,
                entity_resolved=query_scoped_document is not None,
            )
            implicit_sole_document = _should_infer_sole_document_scope(
                request,
                indexed_documents,
                financial_route,
                query_scoped_document,
            )
            if implicit_sole_document:
                sole_document = indexed_documents[0]
                retrieval_document_id = str(sole_document["document_id"])
                retrieval_filename = str(sole_document["filename"])
                retrieval_documents = [sole_document]
            scope_source = (
                "explicit"
                if request.document_id or request.filename
                else "query_entity"
                if query_scoped_document is not None
                else "implicit_sole_document"
                if implicit_sole_document
                else "owner_global"
            )
            log_event(
                logger,
                "chat.retrieval_scope_resolved",
                logging.DEBUG,
                user_id=auth.user.user_id,
                session_id=request.session_id,
                scope_source=scope_source,
                document_ids=[
                    str(document["document_id"])
                    for document in retrieval_documents
                ],
                filename=retrieval_filename,
            )
            use_document_context = _question_needs_document_context(
                request,
                financial_route,
            )
            analysis_metrics = tuple(
                metric
                for metric in financial_route.requested_metrics
                if metric in SUPPORTED_ANALYSIS_METRICS
            )
            analytical_intent = financial_route.intent in {
                FinancialIntent.SINGLE_DOC_ANALYSIS,
                FinancialIntent.MULTI_DOC_COMPARISON,
            } or (
                financial_route.intent
                in {FinancialIntent.EXACT_METRIC, FinancialIntent.COMPARATIVE_METRIC}
                and bool(analysis_metrics)
            )
            if analytical_intent:
                orchestration_route = "deterministic_financial_analysis"
            elif financial_route.intent == FinancialIntent.NOTE_EXPLANATION:
                orchestration_route = "note_table_retrieval"
            elif financial_route.intent == FinancialIntent.UNSUPPORTED_METRIC:
                orchestration_route = "unsupported_metric_guard"
            elif financial_route.intent == FinancialIntent.METRIC_CLARIFICATION:
                orchestration_route = "metric_clarification"
            elif financial_route.intent == FinancialIntent.DOCUMENT_CLARIFICATION:
                orchestration_route = "document_clarification"
            elif use_document_context:
                orchestration_route = "generic_document_rag"
            log_event(
                logger,
                "chat.financial_route",
                logging.INFO if analytical_intent else logging.DEBUG,
                user_id=auth.user.user_id,
                session_id=request.session_id,
                intent=financial_route.intent.value,
                scope=financial_route.scope.value,
                indexed_document_count=financial_route.indexed_document_count,
                reason=financial_route.reason,
                metric=financial_route.metric,
                requested_metrics=list(financial_route.requested_metrics),
                requested_years=list(financial_route.requested_years),
            )
            if has_document_context and not use_document_context:
                log_event(
                    logger,
                    "retrieval.skipped_general_question",
                    logging.DEBUG,
                    user_id=auth.user.user_id,
                    session_id=request.session_id,
                )
            if use_document_context:
                yield _sse_json_event({
                    "type": "status",
                    "message": "Finding relevant document context...",
                })
            requested_metric_status = (
                _document_evidence_status_for_requested_metric(
                    request.question,
                    retrieval_documents,
                    explicit_document_scope=bool(request.document_id or request.filename),
                )
                if use_document_context
                else None
            )
            if analytical_intent:
                deterministic_analysis_called = True
                analysis = build_financial_analysis(
                    auth.user.user_id,
                    retrieval_documents,
                    requested_metrics=analysis_metrics or None,
                )
                comparison_policy = getattr(analysis, "comparison_policy", None)
                analysis_tables = format_analysis_markdown_tables(
                    analysis.documents,
                    comparison_policy,
                )
                for document in analysis.documents:
                    document_id = getattr(document, "document_id", None)
                    if not document_id:
                        continue
                    metric_changes = getattr(document, "metric_changes", [])
                    partial_metric_values = getattr(
                        document,
                        "partial_metric_values",
                        [],
                    )
                    available_metrics_by_document[str(document_id)] = list(
                        dict.fromkeys(
                            [change.metric for change in metric_changes]
                            + [
                                value.metric
                                for value in partial_metric_values
                            ]
                        )
                    )
                    unavailable_metrics_by_document[str(document_id)] = list(
                        getattr(document, "missing_basket_metrics", [])
                    )
                analysis_log_fields = {
                    "financial_intent": financial_route.intent.value,
                    "financial_scope": financial_route.scope.value,
                    "indexed_document_count": analysis.coverage.indexed_document_count,
                    "selected_document_count": len(retrieval_documents),
                    "selected_document_ids": [
                        str(document["document_id"]) for document in retrieval_documents
                    ],
                    "chunks_inspected": sum(
                        document.diagnostics.chunks_inspected
                        for document in analysis.documents
                    ),
                    "metrics_attempted": sum(
                        document.diagnostics.metrics_attempted
                        for document in analysis.documents
                    ),
                    "metrics_with_evidence": sum(
                        document.diagnostics.metrics_with_evidence
                        for document in analysis.documents
                    ),
                    "paired_metrics_found": sum(
                        document.diagnostics.paired_metrics_found
                        for document in analysis.documents
                    ),
                    "documents_with_pairs": analysis.coverage.documents_with_paired_metrics,
                    "metric_pairs_per_document": analysis.coverage.metric_pairs_per_document,
                    "absolute_cross_company_comparison_allowed": getattr(
                        comparison_policy,
                        "absolute_cross_company_comparison_allowed",
                        None,
                    ),
                    "overall_winner_allowed": getattr(
                        comparison_policy,
                        "overall_winner_allowed",
                        None,
                    ),
                    "available_requested_metrics_by_document": (
                        available_metrics_by_document
                    ),
                    "unavailable_requested_metrics_by_document": (
                        unavailable_metrics_by_document
                    ),
                }
                initial_candidate_count = analysis_log_fields["chunks_inspected"]
                log_event(
                    logger,
                    "chat.financial_analysis_coverage",
                    logging.INFO,
                    user_id=auth.user.user_id,
                    session_id=request.session_id,
                    **analysis_log_fields,
                    documents_with_evidence=analysis.coverage.documents_with_evidence,
                    complete=analysis.coverage.complete,
                    generation_called=False,
                    fallback_reason=(
                        "no_supported_paired_metrics" if not analysis.document_ids else None
                    ),
                )
                if analysis.document_ids:
                    analysis_evidence_metadata = _analysis_evidence_metadata(analysis)
                    retrieved_context = RetrievedContext(
                        chunks=analysis.context_chunks,
                        context_status=(
                            "strong" if analysis.coverage.complete else "partial"
                        ),
                        document_ids=analysis.document_ids,
                        chunk_ids=tuple(
                            reference["chunk_id"]
                            for reference in analysis_evidence_metadata
                        ),
                        evidence_metadata=analysis_evidence_metadata,
                        initial_candidate_count=initial_candidate_count,
                    )
                elif financial_route.intent in {
                    FinancialIntent.EXACT_METRIC,
                    FinancialIntent.COMPARATIVE_METRIC,
                }:
                    generic_retrieval_called = True
                    orchestration_route = "generic_document_rag"
                    orchestration_fallback_reason = "deterministic_metric_not_available"
                    analysis_tables = ""
                    retrieved_context = retrieve_context(
                        request.question,
                        retrieval_filename,
                        request.top_k,
                        auth.user.user_id,
                        retrieval_document_id,
                        allow_partial=True,
                        return_status=True,
                    )
                else:
                    raise RetrievalFallback(INSUFFICIENT_EVIDENCE_MESSAGE)
            elif financial_route.intent in {
                FinancialIntent.UNSUPPORTED_METRIC,
                FinancialIntent.METRIC_CLARIFICATION,
                FinancialIntent.DOCUMENT_CLARIFICATION,
            }:
                unsupported_guard_called = (
                    financial_route.intent == FinancialIntent.UNSUPPORTED_METRIC
                )
                document_evidence_status = (
                    requested_metric_status
                    or _document_evidence_status_for_route(
                        financial_route,
                        retrieval_documents,
                        explicit_document_scope=bool(
                            request.document_id or request.filename
                        ),
                    )
                )
                retrieved_context = RetrievedContext(
                    chunks=[],
                    context_status="strong",
                    document_ids=(
                        document_evidence_status.searched_document_ids
                        if document_evidence_status is not None
                        else ()
                    ),
                )
            else:
                try:
                    generic_retrieval_called = use_document_context
                    retrieved_context = (
                        retrieve_context(
                            request.question,
                            retrieval_filename,
                            request.top_k,
                            auth.user.user_id,
                            retrieval_document_id,
                            allow_partial=True,
                            return_status=True,
                            evidence_preference=(
                                "note_table"
                                if financial_route.intent
                                == FinancialIntent.NOTE_EXPLANATION
                                else None
                            ),
                        )
                        if use_document_context
                        else RetrievedContext(chunks=[])
                    )
                except RetrievalFallback:
                    if requested_metric_status is None:
                        raise
                    unsupported_guard_called = True
                    orchestration_route = "unsupported_metric_guard"
                    orchestration_fallback_reason = "requested_metric_not_supported"
                    document_evidence_status = requested_metric_status
                    retrieved_context = RetrievedContext(
                        chunks=[],
                        context_status="strong",
                        document_ids=requested_metric_status.searched_document_ids,
                    )
                if (
                    requested_metric_status is not None
                    and isinstance(retrieved_context, RetrievedContext)
                    and not _retrieved_context_supports_requested_metric(
                        retrieved_context.chunks,
                        requested_metric_status.requested_metric or "",
                    )
                ):
                    unsupported_guard_called = True
                    orchestration_route = "unsupported_metric_guard"
                    orchestration_fallback_reason = "requested_metric_not_supported"
                    document_evidence_status = requested_metric_status
                    retrieved_context = RetrievedContext(
                        chunks=[],
                        context_status="strong",
                        document_ids=requested_metric_status.searched_document_ids,
                    )
            if (
                document_evidence_status is not None
                and document_evidence_status.requested_metric
                and not unavailable_metrics_by_document
            ):
                unavailable_metrics_by_document = {
                    document_id: [document_evidence_status.requested_metric]
                    for document_id in document_evidence_status.searched_document_ids
                }
            if isinstance(retrieved_context, RetrievedContext):
                context_chunks = retrieved_context.chunks
                context_status = retrieved_context.context_status
                document_ids = retrieved_context.document_ids
                final_context_chunk_ids = retrieved_context.chunk_ids
                final_context_metadata = retrieved_context.evidence_metadata
                initial_candidate_count = max(
                    initial_candidate_count,
                    retrieved_context.initial_candidate_count,
                )
            else:
                context_chunks = retrieved_context
                context_status = "strong"
                document_ids = ()
                final_context_chunk_ids = ()
                final_context_metadata = ()
            if use_document_context and not document_ids and retrieval_document_id:
                document_ids = (retrieval_document_id,)
            financial_metadata = (
                _resolve_financial_metadata(auth.user.user_id, document_ids)
                if use_document_context
                else {"currency": None, "unit_scale": None}
            )
            log_event(
                logger,
                "chat.orchestration_resolved",
                logging.INFO,
                user_id=auth.user.user_id,
                session_id=request.session_id,
                intent=financial_route.intent.value,
                route=orchestration_route,
                scope=financial_route.scope.value,
                use_user_documents=request.use_user_documents,
                explicit_document_requested=bool(
                    request.document_id or request.filename
                ),
                resolved_document_count=len(retrieval_documents),
                resolved_document_ids=[
                    str(document["document_id"])
                    for document in retrieval_documents
                ],
                scope_source=scope_source,
                resolved_entity=retrieval_filename or None,
                metric=(
                    financial_route.metric
                    or (
                        document_evidence_status.requested_metric
                        if document_evidence_status is not None
                        else None
                    )
                ),
                requested_metrics=list(financial_route.requested_metrics),
                requested_years=list(financial_route.requested_years),
                available_requested_metrics_by_document=(
                    available_metrics_by_document
                ),
                unavailable_requested_metrics_by_document=(
                    unavailable_metrics_by_document
                ),
                initial_candidate_count=initial_candidate_count,
                final_evidence_count=len(final_context_chunk_ids),
                analysis_path=(
                    "deterministic_financial_analysis"
                    if deterministic_analysis_called
                    else None
                ),
                deterministic_analysis_called=deterministic_analysis_called,
                generic_retrieval_called=generic_retrieval_called,
                unsupported_guard_called=unsupported_guard_called,
                unsupported_guard_result=(
                    document_evidence_status.status.value
                    if document_evidence_status is not None
                    else "not_applied"
                ),
                fallback_reason=orchestration_fallback_reason,
                generation_called=True,
                rag_pipeline_mode=RAG_PIPELINE_IMPLEMENTATION,
            )
            log_event(
                logger,
                "chat.final_prompt_context",
                logging.DEBUG,
                user_id=auth.user.user_id,
                session_id=request.session_id,
                context_status=context_status,
                chunk_ids=list(final_context_chunk_ids),
                evidence_metadata=list(final_context_metadata),
                context_count=len(context_chunks),
            )
            yield _sse_json_event({
                "type": "status",
                "message": "Generating response...",
            })

            if analysis_tables:
                full_answer.append(analysis_tables)
                stream_token_event_count += 1
                yield _sse_json_event({"type": "token", "content": analysis_tables})

            yield _sse_json_event({
                "type": "status",
                "message": "Recalling relevant memory...",
            })
            memory_context = _recall_memory_context(auth.user.user_id, request.question)

            generation_called = True
            if analysis_log_fields:
                log_event(
                    logger,
                    "chat.financial_analysis_generation_started",
                    logging.INFO,
                    user_id=auth.user.user_id,
                    session_id=request.session_id,
                    **analysis_log_fields,
                    generation_called=True,
                    fallback_reason=None,
                )
            try:
                answer_stream = _stream_answer_with_memory(
                    context_chunks,
                    request.question,
                    previous_history,
                    memory_context,
                    context_status,
                    financial_metadata,
                    document_evidence_status,
                    bounded_financial_analysis=bool(analysis_tables),
                )
                iterator = iter(answer_stream)
                while True:
                    try:
                        token = next(iterator)
                    except StopIteration as stopped:
                        if isinstance(stopped.value, GenerationDiagnostics):
                            generation_diagnostics = stopped.value
                        break
                    full_answer.append(token)
                    stream_token_event_count += 1
                    yield _sse_json_event({"type": "token", "content": token})
            except Exception:
                if document_evidence_status is None:
                    raise
                fallback_message = _safe_document_evidence_fallback(
                    document_evidence_status
                )
                full_answer.append(fallback_message)
                stream_token_event_count += 1
                yield _sse_json_event({"type": "token", "content": fallback_message})

            answer_text = "".join(full_answer)
            incomplete_markdown = _has_incomplete_markdown(answer_text)
            generation_interrupted = (
                generation_diagnostics is not None
                and generation_diagnostics.completion_status != "completed"
            )
            if generation_interrupted or incomplete_markdown:
                finish_reason = (
                    generation_diagnostics.finish_reason
                    if generation_diagnostics is not None
                    else "incomplete_markdown"
                )
                if analysis_tables and finish_reason == "length":
                    answer_text = _complete_bounded_analysis_fallback(analysis_tables)
                    persisted_content, persistence_matches = _persist_completed_content(
                        request,
                        auth.user.user_id,
                        answer_text,
                    )
                    if persistence_matches:
                        log_event(
                            logger,
                            "chat.stream_completed_with_deterministic_fallback",
                            logging.WARNING,
                            user_id=auth.user.user_id,
                            session_id=request.session_id,
                            answer_length=len(answer_text),
                            rag_pipeline_mode=RAG_PIPELINE_IMPLEMENTATION,
                            generation_called=True,
                            fallback_reason="output_token_limit",
                            deterministic_fallback_used=True,
                            provider_generated_output_character_count=(
                                generation_diagnostics.accumulated_output_character_count
                                if generation_diagnostics is not None
                                else None
                            ),
                            **_generation_diagnostic_fields(
                                generation_diagnostics,
                                output_character_count=len(answer_text),
                                stream_token_event_count=stream_token_event_count,
                                persisted_content_length=len(persisted_content),
                                persistence_matches=True,
                                completion_status_override=(
                                    "completed_with_deterministic_fallback"
                                ),
                                finish_reason_override=finish_reason,
                            ),
                            **analysis_log_fields,
                        )
                        yield _sse_json_event(
                            {
                                "type": "done",
                                "completion_status": "completed",
                                "content": persisted_content,
                                "content_length": len(answer_text),
                                "persisted_content_length": len(persisted_content),
                                "provider_completion_status": "interrupted",
                                "provider_finish_reason": finish_reason,
                                "deterministic_fallback_used": True,
                            }
                        )
                        yield "data: [DONE]\n\n"
                        return
                persisted_content = _persist_interrupted_content(
                    request,
                    auth.user.user_id,
                    answer_text,
                )
                message = (
                    "Response reached the configured output limit before completion. Please try again."
                    if finish_reason == "length"
                    else "The response ended before its Markdown content was complete."
                    if incomplete_markdown
                    else "The provider stream ended before completion was confirmed. Please try again."
                )
                diagnostic_fields = _generation_diagnostic_fields(
                    generation_diagnostics,
                    output_character_count=len(answer_text),
                    stream_token_event_count=stream_token_event_count,
                    persisted_content_length=len(persisted_content),
                    persistence_matches=False,
                    error=True,
                    completion_status_override="interrupted",
                    finish_reason_override=finish_reason,
                )
                log_event(
                    logger,
                    "chat.stream_interrupted",
                    logging.WARNING,
                    user_id=auth.user.user_id,
                    session_id=request.session_id,
                    rag_pipeline_mode=RAG_PIPELINE_IMPLEMENTATION,
                    generation_called=True,
                    fallback_reason=(
                        "output_token_limit"
                        if finish_reason == "length"
                        else "incomplete_markdown"
                        if incomplete_markdown
                        else "provider_completion_unknown"
                    ),
                    **diagnostic_fields,
                )
                yield _sse_json_event(
                    {
                        "type": "error",
                        "message": message,
                        "partial": bool(answer_text),
                        "completion_status": "interrupted",
                        "finish_reason": finish_reason,
                        "content": persisted_content,
                        "persisted_content_length": len(persisted_content),
                    }
                )
                return

            persisted_content, persistence_matches = _persist_completed_content(
                request,
                auth.user.user_id,
                answer_text,
            )
            if not persistence_matches:
                persisted_content = _persist_interrupted_content(
                    request,
                    auth.user.user_id,
                    persisted_content or answer_text,
                )
                log_event(
                    logger,
                    "chat.stream_interrupted",
                    logging.ERROR,
                    user_id=auth.user.user_id,
                    session_id=request.session_id,
                    rag_pipeline_mode=RAG_PIPELINE_IMPLEMENTATION,
                    generation_called=True,
                    fallback_reason="persistence_mismatch",
                    **_generation_diagnostic_fields(
                        generation_diagnostics,
                        output_character_count=len(answer_text),
                        stream_token_event_count=stream_token_event_count,
                        persisted_content_length=len(persisted_content),
                        persistence_matches=False,
                        error=True,
                        completion_status_override="interrupted",
                        finish_reason_override="persistence_mismatch",
                    ),
                )
                yield _sse_json_event(
                    {
                        "type": "error",
                        "message": "The completed response could not be persisted consistently. Please try again.",
                        "partial": bool(answer_text),
                        "completion_status": "interrupted",
                        "finish_reason": "persistence_mismatch",
                        "content": persisted_content,
                        "persisted_content_length": len(persisted_content),
                    }
                )
                return
            _store_memory_candidate(auth.user.user_id, request.question, answer_text)

            log_event(
                logger,
                "chat.stream_completed",
                user_id=auth.user.user_id,
                session_id=request.session_id,
                answer_length=len(answer_text),
                rag_pipeline_mode=RAG_PIPELINE_IMPLEMENTATION,
                generation_called=True,
                fallback_reason=None,
                **_generation_diagnostic_fields(
                    generation_diagnostics,
                    output_character_count=len(answer_text),
                    stream_token_event_count=stream_token_event_count,
                    persisted_content_length=len(persisted_content),
                    persistence_matches=True,
                ),
                **analysis_log_fields,
            )
            yield _sse_json_event(
                {
                    "type": "done",
                    "completion_status": "completed",
                    "content": persisted_content,
                    "content_length": len(answer_text),
                    "persisted_content_length": len(persisted_content),
                }
            )
            yield "data: [DONE]\n\n"
        except RetrievalFallback as e:
            fallback_message = e.message
            full_answer.append(fallback_message)
            stream_token_event_count += 1
            yield _sse_json_event({"type": "token", "content": fallback_message})
            persisted_content, persistence_matches = _persist_completed_content(
                request,
                auth.user.user_id,
                fallback_message,
            )
            log_event(
                logger,
                "chat.retrieval_fallback",
                user_id=auth.user.user_id,
                session_id=request.session_id,
                rag_pipeline_mode=RAG_PIPELINE_IMPLEMENTATION,
                generation_called=False,
                fallback_reason=(
                    "no_supported_paired_metrics" if analysis_log_fields else "other"
                ),
                persisted_assistant_message_character_count=len(persisted_content),
                persistence_matches_accumulated_output=persistence_matches,
                **analysis_log_fields,
            )
            yield _sse_json_event(
                {
                    "type": "done",
                    "completion_status": "completed",
                    "content": persisted_content,
                    "content_length": len(fallback_message),
                    "persisted_content_length": len(persisted_content),
                }
            )
            yield "data: [DONE]\n\n"
        except HTTPException as e:
            partial_answer = "".join(full_answer)
            persisted_content = _persist_interrupted_content(
                request,
                auth.user.user_id,
                partial_answer,
            )
            log_event(
                logger,
                "chat.stream_failed",
                logging.WARNING,
                user_id=auth.user.user_id,
                session_id=request.session_id,
                reason=e.detail,
                partial=bool(full_answer),
                rag_pipeline_mode=RAG_PIPELINE_IMPLEMENTATION,
                generation_called=generation_called,
                fallback_reason="generation_error" if generation_called else "other",
                **_generation_diagnostic_fields(
                    generation_diagnostics,
                    output_character_count=len(partial_answer),
                    stream_token_event_count=stream_token_event_count,
                    persisted_content_length=len(persisted_content),
                    persistence_matches=False,
                    error=True,
                    completion_status_override="interrupted",
                    finish_reason_override="error",
                ),
            )
            yield _sse_json_event({
                "type": "error",
                "message": e.detail,
                "partial": bool(full_answer),
                "completion_status": "interrupted",
                "finish_reason": "error",
                "content": persisted_content,
                "persisted_content_length": len(persisted_content),
            })
        except GeneratorExit:
            partial_answer = "".join(full_answer)
            persisted_content = _persist_interrupted_content(
                request,
                auth.user.user_id,
                partial_answer,
            )
            log_event(
                logger,
                "chat.stream_interrupted",
                logging.WARNING,
                user_id=auth.user.user_id,
                session_id=request.session_id,
                partial=bool(full_answer),
                rag_pipeline_mode=RAG_PIPELINE_IMPLEMENTATION,
                generation_called=generation_called,
                fallback_reason="generation_error" if generation_called else "other",
                **_generation_diagnostic_fields(
                    generation_diagnostics,
                    output_character_count=len(partial_answer),
                    stream_token_event_count=stream_token_event_count,
                    persisted_content_length=len(persisted_content),
                    persistence_matches=False,
                    disconnect=True,
                    completion_status_override="interrupted",
                    finish_reason_override="disconnect",
                ),
            )
            raise
        except Exception as e:
            partial_answer = "".join(full_answer)
            persisted_content = _persist_interrupted_content(
                request,
                auth.user.user_id,
                partial_answer,
            )
            timed_out = _is_timeout_error(e)
            log_event(
                logger,
                "chat.stream_failed",
                logging.ERROR,
                user_id=auth.user.user_id,
                session_id=request.session_id,
                reason=str(e),
                partial=bool(full_answer),
                rag_pipeline_mode=RAG_PIPELINE_IMPLEMENTATION,
                generation_called=generation_called,
                fallback_reason="generation_error" if generation_called else "other",
                **_generation_diagnostic_fields(
                    generation_diagnostics,
                    output_character_count=len(partial_answer),
                    stream_token_event_count=stream_token_event_count,
                    persisted_content_length=len(persisted_content),
                    persistence_matches=False,
                    timeout=timed_out,
                    error=True,
                    completion_status_override="interrupted",
                    finish_reason_override="timeout" if timed_out else "error",
                ),
            )
            yield _sse_json_event({
                "type": "error",
                "message": str(e),
                "partial": bool(full_answer),
                "completion_status": "interrupted",
                "finish_reason": "timeout" if timed_out else "error",
                "content": persisted_content,
                "persisted_content_length": len(persisted_content),
            })

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


@router.post("/extract")
def extract_json(
    request: ExtractRequest,
    auth: AuthContext = Depends(require_normal_user),
):
    if not request.instruction.strip():
        raise HTTPException(
            status_code=400, detail="Instruction cannot be empty.")

    try:
        context_chunks = retrieve_context(
            request.instruction,
            request.filename,
            request.top_k,
            auth.user.user_id,
            request.document_id,
        )
    except RetrievalFallback as exc:
        log_event(
            logger,
            "chat.extract_insufficient_evidence",
            logging.WARNING,
            user_id=auth.user.user_id,
            filename=request.filename,
            document_id=request.document_id,
        )
        raise HTTPException(status_code=422, detail=exc.message) from exc
    raw_response = extract_financial_json(context_chunks, request.instruction)

    cleaned = raw_response.strip()
    for fence in ["```json", "```"]:
        if cleaned.startswith(fence):
            cleaned = cleaned[len(fence):]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = re.sub(r'(\d),(\d{3})', r'\1\2', cleaned.strip())

    try:
        parsed = json.loads(cleaned)
        log_event(
            logger,
            "chat.extract_succeeded",
            user_id=auth.user.user_id,
            filename=request.filename,
            document_id=request.document_id,
        )
        return parsed
    except json.JSONDecodeError:
        log_event(
            logger,
            "chat.extract_non_json",
            logging.WARNING,
            user_id=auth.user.user_id,
            filename=request.filename,
            document_id=request.document_id,
        )
        return {"warning": "LLM returned non-JSON output.", "raw": raw_response}


@router.post("/history/clear")
def clear_chat_history(
    request: ClearHistoryRequest,
    auth: AuthContext = Depends(require_normal_user),
):
    clear_history(request.session_id, auth.user.user_id)
    return {"message": "Chat history cleared.", "session_id": request.session_id}


@router.get("/sessions", response_model=ChatSessionListResponse)
def list_chat_sessions(auth: AuthContext = Depends(require_normal_user)):
    return ChatSessionListResponse(sessions=list_sessions(auth.user.user_id))


@router.delete("/sessions/{session_id}")
def delete_chat_session(
    session_id: str,
    auth: AuthContext = Depends(require_normal_user),
):
    clear_history(session_id, auth.user.user_id)
    return {"message": "Chat session deleted.", "session_id": session_id}


@router.get("/history/{session_id}")
def get_chat_history(
    session_id: str,
    auth: AuthContext = Depends(require_normal_user),
):
    history = get_history(session_id, auth.user.user_id)
    return {"session_id": session_id, "message_count": len(history), "messages": history}
