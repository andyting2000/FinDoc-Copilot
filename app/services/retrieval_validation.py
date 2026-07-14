import re
from dataclasses import dataclass
from enum import Enum


TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "for",
    "from",
    "in",
    "is",
    "it",
    "me",
    "of",
    "on",
    "or",
    "show",
    "tell",
    "the",
    "this",
    "to",
    "was",
    "what",
    "when",
    "where",
    "which",
    "with",
    "how",
    "much",
    "were",
}

MIN_QUERY_COVERAGE = 0.25
MIN_STRONG_VECTOR_SCORE = 0.75
MIN_AGREEMENT_HYBRID_SCORE = 0.03
MIN_DIRECT_FACT_VECTOR_SCORE = 0.35
MIN_PARTIAL_VECTOR_SCORE = 0.20
MIN_PARTIAL_HYBRID_SCORE = 0.012
MIN_MULTI_CHUNK_MATCHES = 2

SUMMARY_TERMS = {
    "summarize",
    "summary",
    "overview",
    "describe",
    "document",
    "pdf",
    "report",
    "filing",
    "perform",
    "performance",
    "position",
}
DIRECT_FACT_TERMS = {
    "amount",
    "assets",
    "cash",
    "eps",
    "equity",
    "income",
    "liabilities",
    "revenue",
    "sales",
    "value",
    "turnover",
    "profit",
    "loss",
}
EXPLANATORY_TERMS = {
    "breakdown",
    "composition",
    "explain",
    "note",
    "notes",
    "table",
    "made",
}

FINANCIAL_CONCEPT_PATTERNS = {
    "revenue": (
        r"\brevenue\b",
        r"\brevenues\b",
        r"\bnet sales\b",
        r"\bsales\b",
        r"\bturnover\b",
    ),
    "net_income": (
        r"\bnet income\b",
        r"\bnet earnings\b",
        r"\bnet profit\b",
    ),
    "operating_income": (
        r"\boperating income\b",
        r"\bincome from operations\b",
    ),
    "profit_before_tax": (
        r"\bprofit before tax\b",
        r"\bprofit before taxation\b",
        r"\bloss before tax\b",
        r"\bloss before taxation\b",
        r"\bpbt\b",
    ),
    "profit_after_tax": (
        r"\bprofit after tax\b",
        r"\bprofit after taxation\b",
        r"\bloss after tax\b",
        r"\bloss after taxation\b",
        r"\bpat\b",
    ),
    "total_assets": (
        r"\btotal assets\b",
        r"\bassets\b",
    ),
    "total_liabilities": (
        r"\btotal liabilities\b",
        r"\bliabilities\b",
    ),
    "cash": (
        r"\bcash and cash equivalents\b",
        r"\bcash and bank balances\b",
        r"\bbank balances\b",
        r"\bcash equivalents\b",
        r"\bcash\b",
    ),
    "equity": (
        r"\bshareholders'? equity\b",
        r"\bstockholders'? equity\b",
        r"\btotal equity\b",
        r"\bequity\b",
    ),
    "earnings_per_share": (
        r"\bearnings per share\b",
        r"\bdiluted earnings per share\b",
        r"\bbasic earnings per share\b",
        r"\beps\b",
    ),
    "director_balance": (
        r"\bamount due to director\b",
        r"\bamount due to directors\b",
        r"\bdirector balance\b",
        r"\bdirectors?\b",
    ),
    "payables": (
        r"\bother payables\b",
        r"\btrade and other payables\b",
        r"\bpayables\b",
        r"\baccruals\b",
    ),
}

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "I don't have enough evidence in the retrieved document context to answer that. "
    "Try asking about a specific figure, table, section, or reporting period from the uploaded PDF."
)
ASSET_TOTAL_QUERY_RE = re.compile(r"\b(total\s+assets?|assets?\s+total)\b", re.IGNORECASE)
FINANCIAL_STATEMENT_CONTEXT_RE = re.compile(
    r"\b(statement[s]? of financial position|balance sheet|financial position)\b",
    re.IGNORECASE,
)
ASSET_LINE_RE = re.compile(r"\bassets?\b", re.IGNORECASE)
NUMERIC_VALUE_RE = re.compile(r"\(?-?\d[\d,]*(?:\.\d+)?\)?")
YEAR_RE = re.compile(r"\b20\d{2}\b")
UNSUPPORTED_METRIC_RE = re.compile(r"\bebitda\b|\bebit\b", re.IGNORECASE)


class RetrievalEvidenceLevel(str, Enum):
    STRONG = "strong"
    USABLE_PARTIAL = "usable_partial"
    WEAK_RELEVANT = "weak_relevant"
    IRRELEVANT = "irrelevant"
    EMPTY = "empty"


class RetrievalQueryType(str, Enum):
    EXACT_NUMERIC = "exact_numeric"
    COMPARATIVE = "comparative"
    BROAD_SUMMARY = "broad_summary"
    EXPLANATORY = "explanatory"
    UNSUPPORTED = "unsupported"
    DIRECT_METRIC = "direct_metric"
    GENERAL = "general"


@dataclass(frozen=True)
class RetrievalEvidenceAssessment:
    level: RetrievalEvidenceLevel
    reason: str
    meaningful_query_terms: tuple[str, ...] = ()
    matched_query_terms: tuple[str, ...] = ()
    concept_coverage: float = 0.0
    has_hybrid_support: bool = False
    has_vector_support: bool = False
    has_lexical_support: bool = False
    has_table_context: bool = False
    has_section_context: bool = False
    detected_query_type: RetrievalQueryType = RetrievalQueryType.GENERAL
    should_answer: bool = False
    should_retry: bool = False
    should_abstain: bool = True
    query_coverage: float = 0.0
    best_vector_score: float = 0.0
    best_hybrid_score: float = 0.0
    matched_result_count: int = 0
    concept_overlap_count: int = 0
    has_numeric_evidence: bool = False
    has_requested_year_evidence: bool = False


@dataclass(frozen=True)
class RetrievalValidationResult:
    is_sufficient: bool
    reason: str
    query_coverage: float = 0.0
    best_vector_score: float = 0.0
    best_hybrid_score: float = 0.0
    matched_result_count: int = 0
    concept_overlap_count: int = 0
    evidence_level: str = RetrievalEvidenceLevel.EMPTY.value
    detected_query_type: str = RetrievalQueryType.GENERAL.value
    should_answer: bool = False
    should_retry: bool = False
    should_abstain: bool = True
    meaningful_query_terms: tuple[str, ...] = ()
    matched_query_terms: tuple[str, ...] = ()
    concept_coverage: float = 0.0
    has_hybrid_support: bool = False
    has_vector_support: bool = False
    has_lexical_support: bool = False
    has_table_context: bool = False
    has_section_context: bool = False
    has_numeric_evidence: bool = False
    has_requested_year_evidence: bool = False


def assess_retrieval_evidence(query: str, results: list[dict]) -> RetrievalEvidenceAssessment:
    query_terms = tuple(_meaningful_terms(query))
    query_term_set = set(query_terms)
    query_concepts = _financial_concepts(query)
    query_type = detect_query_type(query)
    repairable = _has_repairable_intent(query)

    if not results:
        return _assessment(
            RetrievalEvidenceLevel.EMPTY,
            "no_results",
            query_terms,
            (),
            0.0,
            False,
            False,
            False,
            False,
            False,
            query_type,
            should_answer=False,
            should_retry=repairable,
            query_coverage=0.0,
            best_vector_score=0.0,
            best_hybrid_score=0.0,
            matched_result_count=0,
            concept_overlap_count=0,
            has_numeric_evidence=False,
            has_requested_year_evidence=False,
        )

    stats = _evidence_stats(query, results, query_terms, query_concepts)
    asset_total_support = _asset_total_support(query, results)
    if asset_total_support == "strong":
        return _with_stats(
            RetrievalEvidenceLevel.STRONG,
            "financial_statement_direct_support",
            query_terms,
            query_type,
            stats,
            should_answer=True,
            should_retry=False,
        )
    if asset_total_support == "partial":
        return _with_stats(
            RetrievalEvidenceLevel.USABLE_PARTIAL,
            "financial_statement_partial_support",
            query_terms,
            query_type,
            stats,
            should_answer=True,
            should_retry=False,
        )
    if asset_total_support == "weak":
        return _with_stats(
            RetrievalEvidenceLevel.WEAK_RELEVANT,
            "weak_financial_statement_support",
            query_terms,
            query_type,
            stats,
            should_answer=False,
            should_retry=repairable,
        )

    if query_type == RetrievalQueryType.UNSUPPORTED and not _content_mentions_unsupported_metric(results):
        return _with_stats(
            RetrievalEvidenceLevel.IRRELEVANT,
            "unsupported_metric_absent",
            query_terms,
            query_type,
            stats,
            should_answer=False,
            should_retry=False,
        )

    if query_type == RetrievalQueryType.BROAD_SUMMARY:
        if stats["has_hybrid_support"] or stats["has_lexical_support"] or stats["has_vector_support"]:
            level = (
                RetrievalEvidenceLevel.STRONG
                if stats["matched_result_count"] >= MIN_MULTI_CHUNK_MATCHES or stats["has_hybrid_support"]
                else RetrievalEvidenceLevel.USABLE_PARTIAL
            )
            return _with_stats(
                level,
                "broad_summary",
                query_terms,
                query_type,
                stats,
                should_answer=True,
                should_retry=False,
            )

    if query_type == RetrievalQueryType.EXPLANATORY:
        if stats["matched_result_count"] >= MIN_MULTI_CHUNK_MATCHES:
            return _with_stats(
                RetrievalEvidenceLevel.STRONG,
                "multi_chunk_support",
                query_terms,
                query_type,
                stats,
                should_answer=True,
                should_retry=False,
            )
        if (
            stats["has_table_context"]
            or stats["has_section_context"]
            or stats["has_lexical_support"]
            or stats["concept_overlap_count"]
        ):
            level = (
                RetrievalEvidenceLevel.STRONG
                if stats["has_table_context"] and (stats["has_hybrid_support"] or stats["has_lexical_support"])
                else RetrievalEvidenceLevel.USABLE_PARTIAL
            )
            return _with_stats(
                level,
                "explanatory_context_support",
                query_terms,
                query_type,
                stats,
                should_answer=True,
                should_retry=False,
            )

    if query_type == RetrievalQueryType.COMPARATIVE:
        if stats["concept_overlap_count"] and stats["has_numeric_evidence"]:
            level = (
                RetrievalEvidenceLevel.STRONG
                if stats["has_requested_year_evidence"] and stats["has_hybrid_support"]
                else RetrievalEvidenceLevel.USABLE_PARTIAL
            )
            return _with_stats(
                level,
                "comparative_period_support" if level == RetrievalEvidenceLevel.STRONG else "comparative_partial_support",
                query_terms,
                query_type,
                stats,
                should_answer=True,
                should_retry=level == RetrievalEvidenceLevel.USABLE_PARTIAL and repairable,
            )
        if stats["concept_overlap_count"] or stats["has_lexical_support"]:
            return _with_stats(
                RetrievalEvidenceLevel.WEAK_RELEVANT,
                "comparative_weak_support",
                query_terms,
                query_type,
                stats,
                should_answer=False,
                should_retry=repairable,
            )

    if query_type == RetrievalQueryType.EXACT_NUMERIC:
        if stats["has_numeric_evidence"] and not _year_requirement_met(query, stats):
            return _with_stats(
                RetrievalEvidenceLevel.WEAK_RELEVANT,
                "exact_numeric_missing_period_grounding",
                query_terms,
                query_type,
                stats,
                should_answer=False,
                should_retry=repairable,
            )
        if stats["best_vector_score"] >= MIN_STRONG_VECTOR_SCORE and stats["has_numeric_evidence"]:
            level = (
                RetrievalEvidenceLevel.STRONG
                if stats["has_hybrid_support"] or stats["has_lexical_support"]
                else RetrievalEvidenceLevel.USABLE_PARTIAL
            )
            return _with_stats(
                level,
                "strong_vector_score",
                query_terms,
                query_type,
                stats,
                should_answer=True,
                should_retry=False,
            )
        if stats["concept_overlap_count"] and stats["has_numeric_evidence"] and _year_requirement_met(query, stats):
            level = (
                RetrievalEvidenceLevel.STRONG
                if stats["has_hybrid_support"] or stats["has_lexical_support"]
                else RetrievalEvidenceLevel.USABLE_PARTIAL
            )
            return _with_stats(
                level,
                "metric_concept_overlap" if level == RetrievalEvidenceLevel.USABLE_PARTIAL else "keyword_overlap",
                query_terms,
                query_type,
                stats,
                should_answer=True,
                should_retry=False,
            )
        if stats["has_lexical_support"] or stats["concept_overlap_count"]:
            return _with_stats(
                RetrievalEvidenceLevel.WEAK_RELEVANT,
                "exact_numeric_missing_grounding",
                query_terms,
                query_type,
                stats,
                should_answer=False,
                should_retry=repairable,
            )
        if stats["best_vector_score"] >= MIN_DIRECT_FACT_VECTOR_SCORE and stats["has_numeric_evidence"]:
            return _with_stats(
                RetrievalEvidenceLevel.USABLE_PARTIAL,
                "direct_fact_vector_support",
                query_terms,
                query_type,
                stats,
                should_answer=True,
                should_retry=False,
            )

    if stats["has_lexical_support"] and stats["query_coverage"] >= MIN_QUERY_COVERAGE:
        return _with_stats(
            RetrievalEvidenceLevel.STRONG,
            "keyword_overlap",
            query_terms,
            query_type,
            stats,
            should_answer=True,
            should_retry=False,
        )
    if stats["matched_result_count"] >= MIN_MULTI_CHUNK_MATCHES:
        return _with_stats(
            RetrievalEvidenceLevel.STRONG,
            "multi_chunk_support",
            query_terms,
            query_type,
            stats,
            should_answer=True,
            should_retry=False,
        )
    if stats["query_coverage"] >= MIN_QUERY_COVERAGE:
        return _with_stats(
            RetrievalEvidenceLevel.USABLE_PARTIAL,
            "content_overlap",
            query_terms,
            query_type,
            stats,
            should_answer=True,
            should_retry=False,
        )
    if stats["best_vector_score"] >= MIN_STRONG_VECTOR_SCORE:
        return _with_stats(
            RetrievalEvidenceLevel.USABLE_PARTIAL,
            "strong_vector_score",
            query_terms,
            query_type,
            stats,
            should_answer=True,
            should_retry=False,
        )
    if stats["concept_overlap_count"]:
        return _with_stats(
            RetrievalEvidenceLevel.USABLE_PARTIAL,
            "metric_concept_overlap",
            query_terms,
            query_type,
            stats,
            should_answer=True,
            should_retry=False,
        )
    if query_type == RetrievalQueryType.DIRECT_METRIC and stats["best_vector_score"] >= MIN_DIRECT_FACT_VECTOR_SCORE:
        return _with_stats(
            RetrievalEvidenceLevel.USABLE_PARTIAL,
            "direct_fact_vector_support",
            query_terms,
            query_type,
            stats,
            should_answer=True,
            should_retry=False,
        )
    if stats["best_hybrid_score"] >= MIN_AGREEMENT_HYBRID_SCORE:
        return _with_stats(
            RetrievalEvidenceLevel.USABLE_PARTIAL,
            "retrieval_agreement",
            query_terms,
            query_type,
            stats,
            should_answer=True,
            should_retry=False,
        )
    if (
        stats["matched_result_count"]
        or stats["has_vector_support"]
        or stats["best_hybrid_score"] >= MIN_PARTIAL_HYBRID_SCORE
    ):
        return _with_stats(
            RetrievalEvidenceLevel.WEAK_RELEVANT,
            "weak_relevant",
            query_terms,
            query_type,
            stats,
            should_answer=False,
            should_retry=repairable,
        )

    return _with_stats(
        RetrievalEvidenceLevel.IRRELEVANT,
        "weak_evidence",
        query_terms,
        query_type,
        stats,
        should_answer=False,
        should_retry=repairable,
    )


def validate_retrieval(query: str, results: list[dict]) -> RetrievalValidationResult:
    assessment = assess_retrieval_evidence(query, results)
    return RetrievalValidationResult(
        is_sufficient=assessment.should_answer,
        reason=assessment.reason,
        query_coverage=assessment.query_coverage,
        best_vector_score=assessment.best_vector_score,
        best_hybrid_score=assessment.best_hybrid_score,
        matched_result_count=assessment.matched_result_count,
        concept_overlap_count=assessment.concept_overlap_count,
        evidence_level=assessment.level.value,
        detected_query_type=assessment.detected_query_type.value,
        should_answer=assessment.should_answer,
        should_retry=assessment.should_retry,
        should_abstain=assessment.should_abstain,
        meaningful_query_terms=assessment.meaningful_query_terms,
        matched_query_terms=assessment.matched_query_terms,
        concept_coverage=assessment.concept_coverage,
        has_hybrid_support=assessment.has_hybrid_support,
        has_vector_support=assessment.has_vector_support,
        has_lexical_support=assessment.has_lexical_support,
        has_table_context=assessment.has_table_context,
        has_section_context=assessment.has_section_context,
        has_numeric_evidence=assessment.has_numeric_evidence,
        has_requested_year_evidence=assessment.has_requested_year_evidence,
    )


def detect_query_type(query: str) -> RetrievalQueryType:
    terms = set(_meaningful_terms(query))
    lowered = query.lower()
    query_concepts = _financial_concepts(query)

    if UNSUPPORTED_METRIC_RE.search(query):
        return RetrievalQueryType.UNSUPPORTED
    if _has_comparative_intent(lowered):
        return RetrievalQueryType.COMPARATIVE
    if terms & SUMMARY_TERMS or re.search(r"\b(how did|how has).*\b(perform|performed|position)\b", lowered):
        return RetrievalQueryType.BROAD_SUMMARY
    if terms & EXPLANATORY_TERMS:
        return RetrievalQueryType.EXPLANATORY
    if (
        query_concepts
        and (
            YEAR_RE.search(query)
            or re.search(r"\b(amount|value|total|how much|what was|what were|what is|what are)\b", lowered)
        )
    ):
        return RetrievalQueryType.EXACT_NUMERIC
    if terms & DIRECT_FACT_TERMS or query_concepts:
        return RetrievalQueryType.DIRECT_METRIC
    return RetrievalQueryType.GENERAL


def _assessment(
    level: RetrievalEvidenceLevel,
    reason: str,
    meaningful_query_terms: tuple[str, ...],
    matched_query_terms: tuple[str, ...],
    concept_coverage: float,
    has_hybrid_support: bool,
    has_vector_support: bool,
    has_lexical_support: bool,
    has_table_context: bool,
    has_section_context: bool,
    detected_query_type: RetrievalQueryType,
    *,
    should_answer: bool,
    should_retry: bool,
    query_coverage: float,
    best_vector_score: float,
    best_hybrid_score: float,
    matched_result_count: int,
    concept_overlap_count: int,
    has_numeric_evidence: bool,
    has_requested_year_evidence: bool,
) -> RetrievalEvidenceAssessment:
    return RetrievalEvidenceAssessment(
        level=level,
        reason=reason,
        meaningful_query_terms=meaningful_query_terms,
        matched_query_terms=matched_query_terms,
        concept_coverage=concept_coverage,
        has_hybrid_support=has_hybrid_support,
        has_vector_support=has_vector_support,
        has_lexical_support=has_lexical_support,
        has_table_context=has_table_context,
        has_section_context=has_section_context,
        detected_query_type=detected_query_type,
        should_answer=should_answer,
        should_retry=should_retry,
        should_abstain=not should_answer and not should_retry,
        query_coverage=query_coverage,
        best_vector_score=best_vector_score,
        best_hybrid_score=best_hybrid_score,
        matched_result_count=matched_result_count,
        concept_overlap_count=concept_overlap_count,
        has_numeric_evidence=has_numeric_evidence,
        has_requested_year_evidence=has_requested_year_evidence,
    )


def _with_stats(
    level: RetrievalEvidenceLevel,
    reason: str,
    meaningful_query_terms: tuple[str, ...],
    detected_query_type: RetrievalQueryType,
    stats: dict,
    *,
    should_answer: bool,
    should_retry: bool,
) -> RetrievalEvidenceAssessment:
    return _assessment(
        level,
        reason,
        meaningful_query_terms,
        stats["matched_query_terms"],
        stats["concept_coverage"],
        stats["has_hybrid_support"],
        stats["has_vector_support"],
        stats["has_lexical_support"],
        stats["has_table_context"],
        stats["has_section_context"],
        detected_query_type,
        should_answer=should_answer,
        should_retry=should_retry,
        query_coverage=stats["query_coverage"],
        best_vector_score=stats["best_vector_score"],
        best_hybrid_score=stats["best_hybrid_score"],
        matched_result_count=stats["matched_result_count"],
        concept_overlap_count=stats["concept_overlap_count"],
        has_numeric_evidence=stats["has_numeric_evidence"],
        has_requested_year_evidence=stats["has_requested_year_evidence"],
    )


def _evidence_stats(
    query: str,
    results: list[dict],
    query_terms: tuple[str, ...],
    query_concepts: set[str],
) -> dict:
    query_term_set = set(query_terms)
    result_terms = set()
    matched_result_count = 0
    concept_overlap_count = 0
    content_concepts = set()
    has_table_context = False
    has_section_context = False
    has_numeric_evidence = False
    query_years = set(YEAR_RE.findall(query))
    matched_years = set()

    for result in results:
        content = str(result.get("content", ""))
        content_terms = set(_meaningful_terms(content))
        result_terms.update(content_terms)
        concepts = _financial_concepts(content)
        content_concepts.update(concepts)
        term_overlap = query_term_set & content_terms
        concept_overlap = query_concepts & concepts
        if term_overlap or concept_overlap:
            matched_result_count += 1
        if concept_overlap:
            concept_overlap_count += len(concept_overlap)
        if _has_table_context(result):
            has_table_context = True
        if _has_section_context(result):
            has_section_context = True
        if NUMERIC_VALUE_RE.search(content):
            has_numeric_evidence = True
        if query_years:
            matched_years.update(query_years & set(YEAR_RE.findall(content)))

    matched_query_terms = tuple(sorted(query_term_set & result_terms))
    query_coverage = (
        len(matched_query_terms) / len(query_term_set)
        if query_terms
        else 0.0
    )
    concept_overlap = query_concepts & content_concepts
    concept_coverage = (
        len(concept_overlap) / len(query_concepts)
        if query_concepts
        else 0.0
    )
    best_vector_score = max(
        (float(result.get("vector_score") or 0) for result in results),
        default=0.0,
    )
    best_hybrid_score = max(
        (float(result.get("hybrid_score") or 0) for result in results),
        default=0.0,
    )
    has_keyword_signal = any(result.get("keyword_rank") for result in results)
    has_vector_rank = any(result.get("vector_rank") for result in results)
    has_hybrid_support = any(
        result.get("keyword_rank") and result.get("vector_rank")
        for result in results
    ) or best_hybrid_score >= MIN_AGREEMENT_HYBRID_SCORE

    return {
        "matched_query_terms": matched_query_terms,
        "query_coverage": query_coverage,
        "concept_coverage": concept_coverage,
        "best_vector_score": best_vector_score,
        "best_hybrid_score": best_hybrid_score,
        "matched_result_count": matched_result_count,
        "concept_overlap_count": concept_overlap_count,
        "has_hybrid_support": has_hybrid_support,
        "has_vector_support": has_vector_rank or best_vector_score >= MIN_PARTIAL_VECTOR_SCORE,
        "has_lexical_support": has_keyword_signal or query_coverage >= MIN_QUERY_COVERAGE,
        "has_table_context": has_table_context,
        "has_section_context": has_section_context,
        "has_numeric_evidence": has_numeric_evidence,
        "has_requested_year_evidence": not query_years or query_years.issubset(matched_years),
    }


def _meaningful_terms(text: str) -> list[str]:
    return [
        token
        for token in (raw.lower() for raw in TOKEN_RE.findall(text))
        if token not in STOPWORDS
    ]


def _financial_concepts(text: str) -> set[str]:
    lowered = text.lower()
    concepts = set()
    for concept, patterns in FINANCIAL_CONCEPT_PATTERNS.items():
        if any(re.search(pattern, lowered) for pattern in patterns):
            concepts.add(concept)
    return concepts


def _asset_total_support(query: str, results: list[dict]) -> str | None:
    if not ASSET_TOTAL_QUERY_RE.search(query):
        return None

    combined_text = "\n".join(str(result.get("content", "")) for result in results)
    normalized = " ".join(TOKEN_RE.findall(combined_text.lower()))
    if re.search(r"\b(total assets?|assets? total)\b", normalized):
        return "strong"

    has_statement_context = bool(FINANCIAL_STATEMENT_CONTEXT_RE.search(combined_text))
    asset_numeric_chunks = sum(
        1
        for result in results
        if ASSET_LINE_RE.search(str(result.get("content", "")))
        and NUMERIC_VALUE_RE.search(str(result.get("content", "")))
    )

    if has_statement_context and asset_numeric_chunks >= 1:
        return "partial"
    return "weak"


def _has_table_context(result: dict) -> bool:
    source_type = str(result.get("source_type") or "").lower()
    section = str(result.get("section_heading") or "").lower()
    content = str(result.get("content") or "").lower()
    return (
        source_type == "table"
        or result.get("table_index") is not None
        or "table" in section
        or bool(re.search(r"\b(table|note|notes)\b", content))
    )


def _has_section_context(result: dict) -> bool:
    section = str(result.get("section_heading") or "")
    content = str(result.get("content") or "")
    return bool(section.strip()) or bool(FINANCIAL_STATEMENT_CONTEXT_RE.search(content))


def _has_comparative_intent(text: str) -> bool:
    years = YEAR_RE.findall(text)
    return len(set(years)) >= 2 or bool(
        re.search(r"\b(change|changed|compared|increase|increased|decrease|decreased)\b", text)
    )


def _has_repairable_intent(query: str) -> bool:
    if UNSUPPORTED_METRIC_RE.search(query):
        return False
    normalized = " ".join(TOKEN_RE.findall(query.lower()))
    return bool(
        _financial_concepts(query)
        or re.search(
            r"\b(sales|revenue|turnover|cash|bank balances?|directors?|payables?|accruals?|note|notes|table|breakdown|assets?|liabilities|equity|profit|loss)\b",
            normalized,
        )
        or _has_comparative_intent(normalized)
    )


def _content_mentions_unsupported_metric(results: list[dict]) -> bool:
    return any(UNSUPPORTED_METRIC_RE.search(str(result.get("content", ""))) for result in results)


def _year_requirement_met(query: str, stats: dict) -> bool:
    return not YEAR_RE.search(query) or stats["has_requested_year_evidence"]
