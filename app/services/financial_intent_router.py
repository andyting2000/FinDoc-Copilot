import re
from enum import Enum

from pydantic import BaseModel, ConfigDict

from app.services.retrieval_validation import RetrievalQueryType, detect_query_type


class FinancialIntent(str, Enum):
    EXACT_METRIC = "exact_metric"
    COMPARATIVE_METRIC = "comparative_metric"
    SINGLE_DOC_ANALYSIS = "single_doc_analysis"
    MULTI_DOC_COMPARISON = "multi_doc_comparison"
    SUMMARY_SINGLE_DOC = "summary_single_doc"
    SUMMARY_ALL_DOCS = "summary_all_docs"
    NOTE_EXPLANATION = "note_explanation"
    UNSUPPORTED_METRIC = "unsupported_metric"
    METRIC_CLARIFICATION = "metric_clarification"
    DOCUMENT_CLARIFICATION = "document_clarification"
    GENERAL = "general"


class DocumentScope(str, Enum):
    NO_DOCUMENT = "no_document"
    SINGLE_DOCUMENT = "single_document"
    MULTI_DOCUMENT = "multi_document"
    EXPLICIT_DOCUMENT = "explicit_document"
    AMBIGUOUS = "ambiguous"


class FinancialRoute(BaseModel):
    model_config = ConfigDict(frozen=True)

    intent: FinancialIntent
    scope: DocumentScope
    indexed_document_count: int
    reason: str
    metric: str | None = None
    requested_metrics: tuple[str, ...] = ()
    requested_years: tuple[str, ...] = ()


ANALYSIS_RE = re.compile(
    r"\b(changed?\s+the\s+most|largest\s+(?:financial\s+)?changes?|"
    r"largest\s+increases?\s+and\s+decreases?|"
    r"main\s+increases?\s+and\s+decreases?|most\s+important\s+changes?)\b",
    re.IGNORECASE,
)
MULTI_DOCUMENT_RE = re.compile(
    r"\b(which\s+(?:uploaded\s+)?company|uploaded\s+companies|across\s+(?:the\s+)?(?:uploaded\s+)?"
    r"(?:companies|documents)|compare\s+(?:the\s+)?(?:uploaded\s+)?companies)\b",
    re.IGNORECASE,
)
SUMMARY_RE = re.compile(r"\b(summarize|summary|overview)\b", re.IGNORECASE)
ALL_DOCUMENTS_RE = re.compile(
    r"\b(all|every|across)\b.*\b(documents?|pdfs?|reports?|companies)\b|"
    r"\b(uploaded\s+(?:documents?|pdfs?|reports?|companies))\b",
    re.IGNORECASE,
)
NOTE_RE = re.compile(
    r"\b(explain|what\s+does|why)\b.*\b(note|accounting\s+policy|disclosure)\b|"
    r"\b(note|accounting\s+policy|disclosure)\b.*\b(mean|explain)\b|"
    r"\b(made\s+up\s+of|breakdown|composition)\b",
    re.IGNORECASE,
)
SINGLE_DOCUMENT_ANALYSIS_RE = re.compile(
    r"\b(assess|analyse|analyze|compare|evaluate|review)\b.*"
    r"\b(liquidity|profitability|financial|position|assets?|equity|liabilities|strengths?|risks?)\b|"
    r"\b(liquidity|profitability|financial position|asset position)\b.*"
    r"\b(assess|analyse|analyze|evaluate|review|between|compare)\b",
    re.IGNORECASE,
)
BROAD_MULTI_ANALYSIS_RE = re.compile(
    r"\b(financial strengths? and risks?|liquidity|profitability|asset position|"
    r"major liabilities|reporting period|document facts? and interpretation)\b",
    re.IGNORECASE,
)
LIABILITIES_CATEGORY_RE = re.compile(
    r"\b(main|major)\s+liabilit(?:y|ies)\b|"
    r"\bliabilit(?:y|ies)\s+items?\b|"
    r"\b(?:financial\s+)?obligations?\b|"
    r"\bdebt\s+position\b|"
    r"\bliabilit(?:y|ies)\s+breakdown\b",
    re.IGNORECASE,
)
FINANCIAL_PERFORMANCE_RE = re.compile(r"\bfinancial\s+performance\b", re.IGNORECASE)
FINANCIAL_POSITION_CATEGORY_RE = re.compile(
    r"\b(?:financial|asset)\s+position\b",
    re.IGNORECASE,
)
LIQUIDITY_RE = re.compile(r"\bliquidity\b", re.IGNORECASE)
PROFITABILITY_RE = re.compile(r"\bprofitability\b", re.IGNORECASE)
ANALYTICAL_CATEGORY_RE = re.compile(
    r"\b(?:financial\s+performance|financial\s+position|asset\s+position|"
    r"liquidity|profitability|main\s+liabilities|major\s+liabilities|"
    r"liability\s+items?|liabilities\s+items?|financial\s+obligations?|"
    r"obligations?|debt\s+position|liability\s+breakdown|liabilities\s+breakdown)\b",
    re.IGNORECASE,
)
UNSUPPORTED_METRIC_RE = re.compile(
    r"\b(ebitda|ebit|roic|free cash flow)\b",
    re.IGNORECASE,
)
YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
SUPPORTED_ANALYSIS_YEARS = {"2023", "2024"}

ANALYSIS_METRIC_ORDER = (
    "revenue",
    "profit before tax",
    "total assets",
    "current liabilities",
    "total liabilities",
    "cash and bank balances",
    "equity",
    "trade and other payables",
    "current assets",
    "non-current liabilities",
    "accumulated losses",
    "amount due to director",
    "borrowings",
)
LIABILITIES_METRICS = (
    "current liabilities",
    "total liabilities",
    "trade and other payables",
    "non-current liabilities",
    "amount due to director",
    "borrowings",
)
PROFITABILITY_METRICS = ("revenue", "profit before tax")
LIQUIDITY_METRICS = (
    "current liabilities",
    "cash and bank balances",
    "current assets",
)
ASSET_POSITION_METRICS = (
    "total assets",
    "equity",
    "current assets",
    "accumulated losses",
)
FINANCIAL_PERFORMANCE_METRICS = (
    "revenue",
    "profit before tax",
    "total assets",
    "current liabilities",
    "total liabilities",
    "cash and bank balances",
    "equity",
    "trade and other payables",
)
FINANCIAL_POSITION_METRICS = tuple(
    dict.fromkeys(
        ASSET_POSITION_METRICS
        + LIQUIDITY_METRICS
        + LIABILITIES_METRICS
    )
)
METRIC_PATTERNS = (
    (
        "profit before tax",
        re.compile(
            r"\b(?:profit|loss|profit\s+or\s+loss)\s+before\s+(?:tax|taxation)\b|\bpbt\b",
            re.IGNORECASE,
        ),
    ),
    ("revenue", re.compile(r"\b(?:revenue|revenues|sales|turnover)\b", re.IGNORECASE)),
    ("total assets", re.compile(r"\btotal\s+assets?\b", re.IGNORECASE)),
    ("current assets", re.compile(r"\bcurrent\s+assets?\b", re.IGNORECASE)),
    (
        "non-current liabilities",
        re.compile(r"\bnon(?:\s*-\s*|\s+)current\s+liabilities\b", re.IGNORECASE),
    ),
    (
        "current liabilities",
        re.compile(
            r"(?<!non-)(?<!non )\bcurrent\s+liabilities\b",
            re.IGNORECASE,
        ),
    ),
    ("total liabilities", re.compile(r"\btotal\s+liabilities\b", re.IGNORECASE)),
    (
        "cash and bank balances",
        re.compile(
            r"\b(?:cash\s+and\s+bank\s+balances?|bank\s+balances?|cash\s+at\s+bank)\b",
            re.IGNORECASE,
        ),
    ),
    ("equity", re.compile(r"\b(?:total\s+)?equity\b|\bdeficit\b", re.IGNORECASE)),
    (
        "trade and other payables",
        re.compile(
            r"\b(?:trade\s+and\s+)?other\s+payables?\b|\bpayables?\s+and\s+accruals?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "accumulated losses",
        re.compile(r"\baccumulated\s+(?:losses|deficit)\b", re.IGNORECASE),
    ),
    (
        "amount due to director",
        re.compile(r"\bamounts?\s+due\s+to\s+directors?\b", re.IGNORECASE),
    ),
    (
        "borrowings",
        re.compile(r"\b(?:borrowings?|bank\s+loans?|term\s+loans?)\b", re.IGNORECASE),
    ),
)


def route_financial_intent(
    question: str,
    indexed_documents: list[dict],
    *,
    document_id: str = "",
    filename: str = "",
    entity_resolved: bool = False,
) -> FinancialRoute:
    indexed_count = len(indexed_documents)
    scope = _document_scope(
        question,
        indexed_count,
        document_id=document_id,
        filename=filename,
    )

    requested_years = tuple(dict.fromkeys(YEAR_RE.findall(question)))
    requested_year_set = set(requested_years)
    requested_metrics = requested_financial_metrics(question)
    primary_metric = requested_metrics[0] if requested_metrics else None

    if (
        entity_resolved
        and requested_years
        and not requested_metrics
        and not UNSUPPORTED_METRIC_RE.search(question)
    ):
        return FinancialRoute(
            intent=FinancialIntent.METRIC_CLARIFICATION,
            scope=scope,
            indexed_document_count=indexed_count,
            reason="resolved document entity and year require a financial metric",
            requested_years=requested_years,
        )

    if (
        MULTI_DOCUMENT_RE.search(question)
        and indexed_count >= 2
        and scope != DocumentScope.EXPLICIT_DOCUMENT
        and (
            ANALYSIS_RE.search(question)
            or BROAD_MULTI_ANALYSIS_RE.search(question)
            or requested_metrics
        )
    ):
        return FinancialRoute(
            intent=FinancialIntent.MULTI_DOC_COMPARISON,
            scope=scope,
            indexed_document_count=indexed_count,
            reason="deterministic financial analysis across indexed documents",
            metric=primary_metric,
            requested_metrics=requested_metrics,
            requested_years=requested_years,
        )

    if NOTE_RE.search(question):
        return FinancialRoute(
            intent=FinancialIntent.NOTE_EXPLANATION,
            scope=scope,
            indexed_document_count=indexed_count,
            reason="deterministic note/table explanation classification",
            metric=primary_metric,
            requested_metrics=requested_metrics,
            requested_years=requested_years,
        )

    single_analysis_requested = bool(
        SINGLE_DOCUMENT_ANALYSIS_RE.search(question)
        or ANALYTICAL_CATEGORY_RE.search(question)
        or (
            SUMMARY_RE.search(question)
            and (
                len(requested_metrics) >= 2
                or re.search(r"\bmajor\s+liabilities\b", question, re.IGNORECASE)
            )
        )
    )
    if single_analysis_requested:
        if scope in {DocumentScope.SINGLE_DOCUMENT, DocumentScope.EXPLICIT_DOCUMENT}:
            intent = FinancialIntent.SINGLE_DOC_ANALYSIS
        elif scope == DocumentScope.AMBIGUOUS:
            intent = FinancialIntent.DOCUMENT_CLARIFICATION
        else:
            intent = FinancialIntent.GENERAL
        return FinancialRoute(
            intent=intent,
            scope=scope,
            indexed_document_count=indexed_count,
            reason=(
                "deterministic financial analysis for one resolved document"
                if intent == FinancialIntent.SINGLE_DOC_ANALYSIS
                else "financial analysis requires the user to select one indexed document"
                if intent == FinancialIntent.DOCUMENT_CLARIFICATION
                else "single-document analysis has unresolved document scope"
            ),
            metric=primary_metric,
            requested_metrics=requested_metrics,
            requested_years=requested_years,
        )

    if ANALYSIS_RE.search(question) and requested_year_set == SUPPORTED_ANALYSIS_YEARS:
        if MULTI_DOCUMENT_RE.search(question) and indexed_count >= 2 and scope != DocumentScope.EXPLICIT_DOCUMENT:
            intent = FinancialIntent.MULTI_DOC_COMPARISON
            reason = "coverage-oriented change analysis across indexed documents"
        elif scope in {DocumentScope.SINGLE_DOCUMENT, DocumentScope.EXPLICIT_DOCUMENT}:
            intent = FinancialIntent.SINGLE_DOC_ANALYSIS
            reason = "coverage-oriented change analysis for one document"
        elif scope == DocumentScope.AMBIGUOUS:
            intent = FinancialIntent.DOCUMENT_CLARIFICATION
            reason = "analytical request requires one indexed document to be selected"
        else:
            intent = FinancialIntent.GENERAL
            reason = "analytical request has ambiguous document scope"
        return FinancialRoute(
            intent=intent,
            scope=scope,
            indexed_document_count=indexed_count,
            reason=reason,
            metric=primary_metric,
            requested_metrics=requested_metrics,
            requested_years=requested_years,
        )

    existing_type = detect_query_type(question)
    if existing_type == RetrievalQueryType.UNSUPPORTED or UNSUPPORTED_METRIC_RE.search(question):
        unsupported = UNSUPPORTED_METRIC_RE.search(question)
        return FinancialRoute(
            intent=FinancialIntent.UNSUPPORTED_METRIC,
            scope=scope,
            indexed_document_count=indexed_count,
            reason="unsupported financial metric requires guarded response",
            metric=unsupported.group(1) if unsupported else None,
            requested_years=requested_years,
        )

    if SUMMARY_RE.search(question):
        intent = (
            FinancialIntent.SUMMARY_ALL_DOCS
            if ALL_DOCUMENTS_RE.search(question) and indexed_count >= 2
            else FinancialIntent.SUMMARY_SINGLE_DOC
        )
        return FinancialRoute(
            intent=intent,
            scope=scope,
            indexed_document_count=indexed_count,
            reason="deterministic summary intent classification",
            metric=primary_metric,
            requested_metrics=requested_metrics,
            requested_years=requested_years,
        )
    if existing_type in {RetrievalQueryType.EXACT_NUMERIC, RetrievalQueryType.DIRECT_METRIC}:
        intent = FinancialIntent.EXACT_METRIC
    elif existing_type == RetrievalQueryType.COMPARATIVE:
        intent = FinancialIntent.COMPARATIVE_METRIC
    else:
        intent = FinancialIntent.GENERAL
    return FinancialRoute(
        intent=intent,
        scope=scope,
        indexed_document_count=indexed_count,
        reason=f"mapped existing retrieval type: {existing_type.value}",
        metric=primary_metric,
        requested_metrics=requested_metrics,
        requested_years=requested_years,
    )


def requested_financial_metrics(question: str) -> tuple[str, ...]:
    matched = {
        metric
        for metric, pattern in METRIC_PATTERNS
        if pattern.search(question)
    }
    if LIQUIDITY_RE.search(question):
        matched.update(LIQUIDITY_METRICS)
    if PROFITABILITY_RE.search(question):
        matched.update(PROFITABILITY_METRICS)
    if FINANCIAL_POSITION_CATEGORY_RE.search(question):
        matched.update(FINANCIAL_POSITION_METRICS)
    if FINANCIAL_PERFORMANCE_RE.search(question):
        matched.update(FINANCIAL_PERFORMANCE_METRICS)
    if LIABILITIES_CATEGORY_RE.search(question):
        matched.update(LIABILITIES_METRICS)
    return tuple(metric for metric in ANALYSIS_METRIC_ORDER if metric in matched)


def _document_scope(
    question: str,
    indexed_count: int,
    *,
    document_id: str,
    filename: str,
) -> DocumentScope:
    if document_id.strip() or filename.strip():
        return DocumentScope.EXPLICIT_DOCUMENT
    if indexed_count == 0:
        return DocumentScope.NO_DOCUMENT
    if indexed_count == 1:
        return DocumentScope.SINGLE_DOCUMENT
    if MULTI_DOCUMENT_RE.search(question) or ALL_DOCUMENTS_RE.search(question):
        return DocumentScope.MULTI_DOCUMENT
    return DocumentScope.AMBIGUOUS
