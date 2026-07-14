import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

from pydantic import BaseModel, ConfigDict, Field, field_serializer

from app.db.vector_store import get_chunk_records_by_document
from app.schemas.extraction import FinancialMetric
from app.services.extraction_service import extract_financial_data_from_chunks


CURRENT_YEAR = "2024"
COMPARATIVE_YEAR = "2023"
PERCENTAGE_QUANTUM = Decimal("0.01")

BASKET_METRICS = (
    "revenue",
    "profit before tax",
    "total assets",
    "current liabilities",
    "total liabilities",
    "cash and bank balances",
    "equity",
    "trade and other payables",
)
EXTENDED_ANALYSIS_METRICS = (
    "current assets",
    "non-current liabilities",
    "accumulated losses",
    "amount due to director",
    "borrowings",
)
SUPPORTED_ANALYSIS_METRICS = BASKET_METRICS + EXTENDED_ANALYSIS_METRICS
LIABILITY_METRICS = {
    "current liabilities",
    "non-current liabilities",
    "total liabilities",
    "trade and other payables",
    "amount due to director",
    "borrowings",
}

CASH_AND_BANK_BALANCES = "cash and bank balances"
CASH_AND_CASH_EQUIVALENTS_AT_YEAR_END = "cash_and_cash_equivalents_at_year_end"
NET_CHANGE_IN_CASH_AND_CASH_EQUIVALENTS = "net_change_in_cash_and_cash_equivalents"
CASH_AND_CASH_EQUIVALENTS_AT_BEGINNING_OF_YEAR = (
    "cash_and_cash_equivalents_at_beginning_of_year"
)

CANONICAL_BASKET_NAMES = {
    "revenue": "revenue",
    "profit before tax": "profit before tax",
    "total assets": "total assets",
    "total liabilities": "total liabilities",
    CASH_AND_BANK_BALANCES: CASH_AND_BANK_BALANCES,
    "equity": "equity",
    "trade payables": "trade and other payables",
    "other payables": "trade and other payables",
    "current assets": "current assets",
    "non-current liabilities": "non-current liabilities",
    "accumulated losses": "accumulated losses",
    "accumulated deficit": "accumulated losses",
    "amount due to director": "amount due to director",
    "amount due to directors": "amount due to director",
    "loan": "borrowings",
    "loans": "borrowings",
    "borrowing": "borrowings",
    "borrowings": "borrowings",
}

SUPPLEMENTAL_ALIASES = {
    "current assets": ("current assets",),
    "non-current liabilities": (
        "non-current liabilities",
        "non current liabilities",
    ),
    "current liabilities": ("current liabilities",),
    "trade and other payables": (
        "trade and other payables",
        "trade & other payables",
        "other payables and accruals",
        "other payable",
        "sundry payables",
    ),
    "accumulated losses": ("accumulated losses", "accumulated deficit"),
    "amount due to director": (
        "amount due to director",
        "amounts due to director",
    ),
    "borrowings": ("borrowings", "borrowing", "bank loan", "term loan"),
}

MONEY_RE = re.compile(r"(?<![A-Za-z0-9])\(?-?\d[\d,]*(?:\.\d+)?\)?")
YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
V2_HEADER_PREFIX = "header:"
V2_METRIC_PREFIX = "metric:"
V2_VALUES_PREFIX = "values:"
KNOWN_CURRENCY_RE = re.compile(r"(?i)\b(?:rm|myr|usd|sgd|eur|gbp)\b")
EMPTY_VALUE_MARKERS = {"", "-", "--", "- -", "n/a", "na"}
CASH_FLOW_EQUIVALENTS_RE = re.compile(
    r"\bcash and cash equivalents?\b|\bcash equivalents?\b"
)
CASH_MOVEMENT_RE = re.compile(
    r"\bnet\b.*\b(?:decrease|increase)\b.*\bcash(?: and cash equivalents?)?\b"
)
CASH_BEGINNING_RE = re.compile(
    r"\bcash and cash equivalents?\b.*\b(?:at )?(?:the )?beginning\b"
)
CASH_YEAR_END_RE = re.compile(
    r"\bcash and cash equivalents?\b.*\b(?:at |as at )?(?:the )?(?:end|year end)\b"
)
CASH_AND_BANK_BALANCES_RE = re.compile(
    r"\b(?:cash and bank balances?|cash at bank|bank balances?)\b"
)
FINANCIAL_POSITION_RE = re.compile(
    r"\b(?:statement of financial position|balance sheet|financial position)\b"
)
PAGE_HEADER_COMMENT_RE = re.compile(
    r"<!--\s*pageheader\s*=\s*[\"']?(?P<value>.*?)[\"']?\s*-->",
    re.IGNORECASE,
)
REGISTRATION_NUMBER_RE = re.compile(
    r"(?:company\s*(?:no\.?|number)?\s*[:\-]?\s*)?"
    r"(?P<number>\d{6,}(?:\s*\(\s*[\dA-Za-z\s-]+\s*\))?)",
    re.IGNORECASE,
)

BASKET_ALIASES = {
    "revenue": ("revenue", "revenues", "net sales", "sales", "turnover"),
    "profit before tax": (
        "profit before tax",
        "profit before taxation",
        "profit or loss before tax",
        "profit or loss before taxation",
        "loss before tax",
        "loss before taxation",
        "profit loss before tax",
        "profit loss before taxation",
    ),
    "total assets": ("total assets",),
    "current assets": ("current assets",),
    "non-current liabilities": (
        "non-current liabilities",
        "non current liabilities",
    ),
    "current liabilities": ("current liabilities",),
    "total liabilities": ("total liabilities",),
    "cash and bank balances": (
        "cash and bank balances",
        "cash and bank balance",
        "cash at bank",
        "bank balances",
        "bank balance",
    ),
    "equity": (
        "total equity",
        "shareholders equity",
        "shareholder's equity",
        "stockholders equity",
    ),
    "trade and other payables": (
        "trade and other payables",
        "trade and other payable",
        "trade & other payables",
        "other payables and accruals",
        "other payables",
        "trade payables",
        "trade creditors",
        "other payable",
        "sundry payables",
    ),
    "accumulated losses": ("accumulated losses", "accumulated deficit"),
    "amount due to director": (
        "amount due to director",
        "amounts due to director",
        "amount due to directors",
        "amounts due to directors",
    ),
    "borrowings": (
        "borrowings",
        "borrowing",
        "bank loan",
        "bank loans",
        "term loan",
        "term loans",
    ),
}


class MetricChange(BaseModel):
    model_config = ConfigDict(frozen=True)

    metric: str
    row_label: str | None = None
    current_year: str
    comparative_year: str
    current_value: Decimal
    comparative_value: Decimal
    absolute_change: Decimal
    percentage_change: Decimal | None = None
    percentage_change_reason: str | None = None
    interpretation: str | None = None
    direction: str | None = None
    currency: str | None = None
    unit: str | None = None
    source_text: str
    source_page: int | None = None
    source_chunk: int | None = None
    source_table_index: int | None = None

    @field_serializer(
        "current_value",
        "comparative_value",
        "absolute_change",
        "percentage_change",
    )
    def serialize_decimal(self, value: Decimal | None) -> str | None:
        return format(value, "f") if value is not None else None


class PartialMetricValue(BaseModel):
    model_config = ConfigDict(frozen=True)

    metric: str
    row_label: str | None = None
    current_year: str
    comparative_year: str
    current_value: Decimal
    comparative_value: Decimal | None = None
    currency: str | None = None
    unit: str | None = None
    source_text: str
    source_page: int | None = None
    source_chunk: int | None = None
    source_table_index: int | None = None

    @field_serializer("current_value", "comparative_value")
    def serialize_decimal(self, value: Decimal | None) -> str | None:
        return format(value, "f") if value is not None else None


class MetricEvidenceCandidate(BaseModel):
    model_config = ConfigDict(frozen=True)

    metric: str
    aliases_matched: tuple[str, ...]
    source_chunk: int | None = None
    source_page: int | None = None
    source_table_index: int | None = None
    explicit_years: tuple[str, ...] = ()
    inferred_years: tuple[str, ...] = ()
    numeric_values_detected: int = 0
    accepted: bool = False
    rejection_reason: str | None = None


class FinancialAnalysisDiagnostics(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunks_inspected: int
    metrics_attempted: int
    metrics_with_evidence: int
    paired_metrics_found: int
    candidates: list[MetricEvidenceCandidate] = Field(default_factory=list)


class _V2MetricExtraction(BaseModel):
    model_config = ConfigDict(frozen=True)

    metrics: list[FinancialMetric] = Field(default_factory=list)
    candidates: list[MetricEvidenceCandidate] = Field(default_factory=list)


class DocumentFinancialAnalysis(BaseModel):
    model_config = ConfigDict(frozen=True)

    document_id: str
    filename: str
    company_name: str | None = None
    metric_changes: list[MetricChange] = Field(default_factory=list)
    partial_metric_values: list[PartialMetricValue] = Field(default_factory=list)
    missing_basket_metrics: list[str] = Field(default_factory=list)
    incomplete_metric_periods: dict[str, list[str]] = Field(default_factory=dict)
    diagnostics: FinancialAnalysisDiagnostics


class AnalysisCoverage(BaseModel):
    model_config = ConfigDict(frozen=True)

    indexed_document_count: int
    documents_with_evidence: int
    documents_with_paired_metrics: int
    metric_pairs_per_document: dict[str, int]
    complete: bool


class CrossCompanyComparisonPolicy(BaseModel):
    model_config = ConfigDict(frozen=True)

    absolute_cross_company_comparison_allowed: bool
    percentage_cross_company_comparison_allowed: bool
    overall_winner_allowed: bool
    reason: str
    allowed_claims: tuple[str, ...] = ()


class FinancialAnalysisResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    documents: list[DocumentFinancialAnalysis]
    coverage: AnalysisCoverage
    comparison_policy: CrossCompanyComparisonPolicy
    context_chunks: list[str]
    document_ids: tuple[str, ...]


@dataclass(frozen=True)
class _V2Header:
    cells: tuple[str, ...]
    year_positions: dict[str, int]
    explicit_years: tuple[str, ...]
    inferred_years: tuple[str, ...] = ()


def calculate_metric_change(
    *,
    metric: str,
    current_value: Decimal,
    comparative_value: Decimal,
    row_label: str | None = None,
    currency: str | None = None,
    unit: str | None = None,
    source_text: str,
    source_page: int | None = None,
    source_chunk: int | None = None,
    source_table_index: int | None = None,
) -> MetricChange:
    absolute_change = current_value - comparative_value
    percentage_change = None
    percentage_change_reason = None
    if comparative_value == Decimal("0"):
        percentage_change_reason = "zero_comparative_value"
    elif _crossed_zero(current_value, comparative_value):
        percentage_change_reason = "crossed_zero"
    else:
        percentage_change = (
            absolute_change / comparative_value * Decimal("100")
        ).quantize(PERCENTAGE_QUANTUM, rounding=ROUND_HALF_UP)
    interpretation, direction = _interpret_metric_change(
        metric,
        current_value,
        comparative_value,
        percentage_change_reason,
    )
    return MetricChange(
        metric=metric,
        row_label=row_label,
        current_year=CURRENT_YEAR,
        comparative_year=COMPARATIVE_YEAR,
        current_value=current_value,
        comparative_value=comparative_value,
        absolute_change=absolute_change,
        percentage_change=percentage_change,
        percentage_change_reason=percentage_change_reason,
        interpretation=interpretation,
        direction=direction,
        currency=currency,
        unit=unit,
        source_text=source_text,
        source_page=source_page,
        source_chunk=source_chunk,
        source_table_index=source_table_index,
    )


def _crossed_zero(current_value: Decimal, comparative_value: Decimal) -> bool:
    return (
        current_value > Decimal("0") and comparative_value < Decimal("0")
    ) or (
        current_value < Decimal("0") and comparative_value > Decimal("0")
    )


def _interpret_metric_change(
    metric: str,
    current_value: Decimal,
    comparative_value: Decimal,
    percentage_change_reason: str | None,
) -> tuple[str, str | None]:
    if current_value == comparative_value:
        if metric == "profit before tax":
            return "profit or loss unchanged", "unchanged"
        if metric == "equity":
            return "equity or deficit unchanged", "unchanged"
        return "unchanged", "unchanged"
    if percentage_change_reason == "crossed_zero":
        if metric == "profit before tax":
            if comparative_value < 0 < current_value:
                return "moved from loss to profit", "improvement"
            return "moved from profit to loss", "deterioration"
        if metric == "equity":
            if comparative_value < 0 < current_value:
                return "moved from deficit to positive equity", "improvement"
            return "moved from positive equity to deficit", "deterioration"
        return "crossed zero", None

    if metric == "profit before tax":
        if comparative_value < 0 and current_value < 0:
            return (
                ("loss reduced", "improvement")
                if current_value > comparative_value
                else ("loss increased", "deterioration")
            )
        return (
            ("profit increased", "improvement")
            if current_value > comparative_value
            else ("profit decreased", "deterioration")
        )

    if metric == "equity":
        if comparative_value < 0 and current_value < 0:
            return (
                ("deficit reduced", "improvement")
                if current_value > comparative_value
                else ("deficit increased", "deterioration")
            )
        return (
            ("equity increased", "improvement")
            if current_value > comparative_value
            else ("equity decreased", "deterioration")
        )

    if metric in LIABILITY_METRICS:
        return (
            ("increased", "deterioration")
            if current_value > comparative_value
            else ("decreased", "improvement")
        )

    return (
        ("increased", "improvement")
        if current_value > comparative_value
        else ("decreased", "deterioration")
    )


def build_financial_analysis(
    owner_user_id: str,
    indexed_documents: list[dict],
    requested_metrics: tuple[str, ...] | None = None,
) -> FinancialAnalysisResult:
    analyses = []
    documents_with_evidence = 0
    metric_pairs_per_document = {}
    selected_metrics = tuple(
        metric
        for metric in (requested_metrics or BASKET_METRICS)
        if metric in SUPPORTED_ANALYSIS_METRICS
    )
    if not selected_metrics:
        selected_metrics = BASKET_METRICS

    for document in indexed_documents:
        document_id = str(document["document_id"])
        chunks = get_chunk_records_by_document(document_id, owner_user_id)
        if chunks:
            documents_with_evidence += 1
        v2_extraction = extract_v2_financial_metrics(chunks)
        data, _status = extract_financial_data_from_chunks(chunks, use_llm_assist=False)
        metrics = list(v2_extraction.metrics)
        metrics.extend(data.metrics)
        metrics.extend(_supplemental_metrics(chunks, metrics))
        changes = [
            change
            for change in _paired_basket_changes(metrics)
            if change.metric in selected_metrics
        ]
        paired_names = {change.metric for change in changes}
        partial_values = [
            value
            for value in _partial_basket_values(metrics, paired_names)
            if value.metric in selected_metrics
        ]
        present = paired_names | {value.metric for value in partial_values}
        incomplete_metric_periods = {
            value.metric: [COMPARATIVE_YEAR]
            for value in partial_values
            if value.comparative_value is None
        }
        filename = str(document.get("filename") or document_id)
        metric_pairs_per_document[document_id] = len(changes)
        metrics_with_evidence = len(
            {candidate.metric for candidate in v2_extraction.candidates if candidate.accepted}
        )
        diagnostics = FinancialAnalysisDiagnostics(
            chunks_inspected=len(chunks),
            metrics_attempted=len(selected_metrics),
            metrics_with_evidence=metrics_with_evidence,
            paired_metrics_found=len(changes),
            candidates=v2_extraction.candidates,
        )
        analyses.append(
            DocumentFinancialAnalysis(
                document_id=document_id,
                filename=filename,
                company_name=data.company_name,
                metric_changes=changes,
                partial_metric_values=partial_values,
                missing_basket_metrics=[
                    name for name in selected_metrics if name not in present
                ],
                incomplete_metric_periods=incomplete_metric_periods,
                diagnostics=diagnostics,
            )
        )

    documents_with_pairs = sum(bool(item.metric_changes) for item in analyses)
    complete = bool(analyses) and all(
        not item.missing_basket_metrics and not item.incomplete_metric_periods
        for item in analyses
    )
    coverage = AnalysisCoverage(
        indexed_document_count=len(indexed_documents),
        documents_with_evidence=documents_with_evidence,
        documents_with_paired_metrics=documents_with_pairs,
        metric_pairs_per_document=metric_pairs_per_document,
        complete=complete,
    )
    comparison_policy = _build_cross_company_comparison_policy(analyses, coverage)
    return FinancialAnalysisResult(
        documents=analyses,
        coverage=coverage,
        comparison_policy=comparison_policy,
        context_chunks=_format_analysis_context(analyses, coverage, comparison_policy),
        document_ids=tuple(
            item.document_id
            for item in analyses
            if item.metric_changes or item.partial_metric_values
        ),
    )


def _build_cross_company_comparison_policy(
    analyses: list[DocumentFinancialAnalysis],
    coverage: AnalysisCoverage,
) -> CrossCompanyComparisonPolicy:
    documents_with_changes = [analysis for analysis in analyses if analysis.metric_changes]
    if len(documents_with_changes) < 2:
        return CrossCompanyComparisonPolicy(
            absolute_cross_company_comparison_allowed=False,
            percentage_cross_company_comparison_allowed=False,
            overall_winner_allowed=False,
            reason="single_document_or_insufficient_document_coverage",
            allowed_claims=("per_company_supported_changes",),
        )
    if (
        coverage.documents_with_paired_metrics != coverage.indexed_document_count
        or not coverage.complete
    ):
        return CrossCompanyComparisonPolicy(
            absolute_cross_company_comparison_allowed=False,
            percentage_cross_company_comparison_allowed=False,
            overall_winner_allowed=False,
            reason="incomplete_document_coverage",
            allowed_claims=("per_company_supported_changes", "per_company_internal_rankings"),
        )

    grouped = _metric_changes_by_name(documents_with_changes)
    shared_groups = [
        changes
        for changes in grouped.values()
        if len(changes) == len(documents_with_changes)
    ]
    if not shared_groups:
        return CrossCompanyComparisonPolicy(
            absolute_cross_company_comparison_allowed=False,
            percentage_cross_company_comparison_allowed=False,
            overall_winner_allowed=False,
            reason="no_shared_metric_evidence",
            allowed_claims=("per_company_supported_changes", "per_company_internal_rankings"),
        )

    all_changes = [
        change
        for analysis in documents_with_changes
        for change in analysis.metric_changes
    ]
    reason = _cross_company_metadata_reason(all_changes)
    percentage_allowed = any(
        all(change.percentage_change is not None for change in changes)
        for changes in shared_groups
    )
    if reason is not None:
        claims = ["per_company_supported_changes", "per_company_internal_rankings"]
        if percentage_allowed:
            claims.append("cautious_shared_metric_percentage_comparison")
        return CrossCompanyComparisonPolicy(
            absolute_cross_company_comparison_allowed=False,
            percentage_cross_company_comparison_allowed=percentage_allowed,
            overall_winner_allowed=False,
            reason=reason,
            allowed_claims=tuple(claims),
        )

    return CrossCompanyComparisonPolicy(
        absolute_cross_company_comparison_allowed=True,
        percentage_cross_company_comparison_allowed=percentage_allowed,
        overall_winner_allowed=True,
        reason="compatible_currency_unit_and_document_coverage",
        allowed_claims=(
            "per_company_supported_changes",
            "shared_metric_absolute_comparison",
            "cautious_shared_metric_percentage_comparison",
        ),
    )


def _metric_changes_by_name(
    analyses: list[DocumentFinancialAnalysis],
) -> dict[str, list[MetricChange]]:
    grouped: dict[str, list[MetricChange]] = {}
    for analysis in analyses:
        for change in analysis.metric_changes:
            grouped.setdefault(change.metric, []).append(change)
    return grouped


def _cross_company_metadata_reason(changes: list[MetricChange]) -> str | None:
    currencies = {change.currency for change in changes}
    units = {change.unit for change in changes}
    if None in currencies:
        return "missing_currency"
    if None in units:
        return "missing_unit"
    if len(currencies) != 1:
        return "incompatible_currency"
    if len(units) != 1:
        return "incompatible_unit"
    return None


def extract_v2_financial_metrics(chunks: list[dict]) -> _V2MetricExtraction:
    metrics = []
    candidates = []
    for chunk in chunks:
        chunk_metrics, chunk_candidates = _extract_v2_metrics_from_chunk(chunk)
        metrics.extend(chunk_metrics)
        candidates.extend(chunk_candidates)
    return _V2MetricExtraction(metrics=metrics, candidates=candidates)


def _extract_v2_metrics_from_chunk(
    chunk: dict,
) -> tuple[list[FinancialMetric], list[MetricEvidenceCandidate]]:
    header = None
    pending_label = None
    pending_header = None
    metrics = []
    candidates = []

    for raw_line in str(chunk.get("content") or "").splitlines():
        line = raw_line.strip()
        lowered = line.casefold()
        if lowered.startswith(V2_HEADER_PREFIX):
            header = _parse_v2_header(line[len(V2_HEADER_PREFIX):])
            continue
        if lowered.startswith(V2_METRIC_PREFIX):
            pending_label = line[len(V2_METRIC_PREFIX):].strip()
            pending_header = header
            continue
        if lowered.startswith(V2_VALUES_PREFIX) and pending_label is not None:
            metric, candidate = _v2_metric_from_record(
                pending_label,
                line[len(V2_VALUES_PREFIX):].strip(),
                pending_header,
                chunk,
            )
            candidates.append(candidate)
            if metric is not None:
                metrics.append(metric)
            pending_label = None
            pending_header = None
    return metrics, candidates


def _parse_v2_header(value: str) -> _V2Header | None:
    cells = tuple(cell.strip() for cell in value.split("|"))
    year_positions = {}
    for index, cell in enumerate(cells):
        match = re.match(r"^\s*((?:19|20)\d{2})\b", cell)
        if match:
            year_positions[match.group(1)] = index
    if CURRENT_YEAR not in year_positions:
        return None
    explicit_years = tuple(year_positions)
    inferred_years = ()
    if COMPARATIVE_YEAR not in year_positions:
        current_index = year_positions[CURRENT_YEAR]
        trailing = list(range(current_index + 1, len(cells)))
        if (
            len(trailing) == 1
            and _is_money_header_cell(cells[current_index])
            and _is_money_header_cell(cells[trailing[0]])
        ):
            year_positions[COMPARATIVE_YEAR] = trailing[0]
            inferred_years = (COMPARATIVE_YEAR,)
    return _V2Header(
        cells=cells,
        year_positions=year_positions,
        explicit_years=explicit_years,
        inferred_years=inferred_years,
    )


def _v2_metric_from_record(
    label: str,
    values_text: str,
    header: _V2Header | None,
    chunk: dict,
) -> tuple[FinancialMetric | None, MetricEvidenceCandidate]:
    metric_name, aliases = _match_metric_label(label, chunk)
    years = header.explicit_years if header is not None else ()
    values = [cell.strip() for cell in values_text.split("|")]
    numeric_count = sum(_parse_financial_number(cell) is not None for cell in values)
    candidate = MetricEvidenceCandidate(
        metric=metric_name or "unmapped",
        aliases_matched=aliases,
        source_chunk=chunk.get("chunk_index"),
        source_page=chunk.get("page_number"),
        source_table_index=chunk.get("table_index"),
        explicit_years=years,
        inferred_years=(header.inferred_years if header is not None else ()),
        numeric_values_detected=numeric_count,
        rejection_reason=None,
    )
    if metric_name is None:
        reason = (
            "cash_metric_not_explicit_financial_position_balance"
            if _is_cash_related_label(label)
            else "metric_not_in_basket"
        )
        return None, candidate.model_copy(update={"rejection_reason": reason})
    if _is_rejected_metric_row(label, metric_name):
        return None, candidate.model_copy(update={"rejection_reason": "unrelated_metric_row"})
    if header is None:
        return None, candidate.model_copy(update={"rejection_reason": "missing_explicit_year_header"})

    positions = _v2_value_positions(header, values)
    if positions is None:
        return None, candidate.model_copy(update={"rejection_reason": "ambiguous_value_column_order"})
    current_value = _parse_financial_number(values[positions[CURRENT_YEAR]])
    comparative_position = positions.get(COMPARATIVE_YEAR)
    comparative_value = (
        _parse_financial_number(values[comparative_position])
        if comparative_position is not None
        else None
    )
    if current_value is None:
        return None, candidate.model_copy(update={"rejection_reason": "missing_or_invalid_year_value"})

    source_text = f"Metric: {label}\nValues: {values_text}"
    return (
        FinancialMetric(
            name=metric_name,
            value=current_value,
            comparative_value=comparative_value,
            current_year=CURRENT_YEAR,
            comparative_year=COMPARATIVE_YEAR,
            row_label=label,
            currency=_currency_from_values(values),
            source_text=source_text,
            source_page=chunk.get("page_number"),
            source_chunk=chunk.get("chunk_index"),
            source_table_index=chunk.get("table_index"),
            section_heading=chunk.get("section_heading"),
            source_type="deterministic_v2_table",
        ),
        candidate.model_copy(update={"accepted": True}),
    )


def _v2_value_positions(header: _V2Header, values: list[str]) -> dict[str, int] | None:
    header_cells = header.cells
    year_positions = header.year_positions
    has_note_column = bool(header_cells) and _is_note_header_cell(header_cells[0])
    if COMPARATIVE_YEAR not in year_positions and has_note_column:
        current_index = year_positions[CURRENT_YEAR]
        if current_index != len(header_cells) - 1:
            return None
        if len(values) == len(header_cells) + 1 and _looks_like_note_reference(values[0]):
            positions = {
                CURRENT_YEAR: current_index,
                COMPARATIVE_YEAR: current_index + 1,
            }
        elif len(values) == len(header_cells) and _looks_like_note_reference(values[0]):
            positions = {CURRENT_YEAR: current_index}
        elif len(values) == len(header_cells) - 1:
            positions = {CURRENT_YEAR: current_index - 1}
        else:
            return None
    elif len(values) == len(header_cells):
        positions = dict(year_positions)
    elif (
        len(values) == len(header_cells) - 1
        and header_cells
        and not _is_year_header_cell(header_cells[0])
    ):
        positions = {year: index - 1 for year, index in year_positions.items()}
    else:
        return None
    if any(index < 0 or index >= len(values) for index in positions.values()):
        return None
    return positions


def _is_money_header_cell(cell: str) -> bool:
    return KNOWN_CURRENCY_RE.search(cell) is not None


def _is_note_header_cell(cell: str) -> bool:
    return re.fullmatch(r"notes?", cell.strip(), re.IGNORECASE) is not None


def _looks_like_note_reference(value: str) -> bool:
    match = re.fullmatch(r"(\d{1,2})(?:\([a-z0-9]+\))?", value.strip(), re.IGNORECASE)
    return match is not None and int(match.group(1)) <= 99


def _is_year_header_cell(cell: str) -> bool:
    return re.match(r"^\s*(?:19|20)\d{2}\b", cell) is not None


def _match_basket_metric(label: str) -> tuple[str | None, tuple[str, ...]]:
    normalized = _normalize_label(label)
    if "total equity and liabilities" in normalized:
        return None, ()
    for metric, aliases in BASKET_ALIASES.items():
        matched = tuple(alias for alias in aliases if alias in normalized)
        if matched:
            return metric, matched
    return None, ()


def _match_metric_label(label: str, chunk: dict) -> tuple[str | None, tuple[str, ...]]:
    cash_metric = _classify_cash_metric(label, chunk)
    if cash_metric is not None:
        return cash_metric, (_normalize_label(label),)
    if _is_cash_related_label(label):
        return None, ()
    return _match_basket_metric(label)


def _classify_cash_metric(label: str, chunk: dict) -> str | None:
    normalized = _normalize_label(label)
    if CASH_MOVEMENT_RE.search(normalized):
        return NET_CHANGE_IN_CASH_AND_CASH_EQUIVALENTS
    if CASH_BEGINNING_RE.search(normalized):
        return CASH_AND_CASH_EQUIVALENTS_AT_BEGINNING_OF_YEAR
    if CASH_YEAR_END_RE.search(normalized):
        return CASH_AND_CASH_EQUIVALENTS_AT_YEAR_END
    if CASH_AND_BANK_BALANCES_RE.search(normalized) and _has_financial_position_context(chunk):
        return CASH_AND_BANK_BALANCES
    return None


def _is_cash_related_label(label: str) -> bool:
    normalized = _normalize_label(label)
    return bool(
        CASH_FLOW_EQUIVALENTS_RE.search(normalized)
        or CASH_AND_BANK_BALANCES_RE.search(normalized)
    )


def _has_financial_position_context(chunk: dict) -> bool:
    context = "\n".join(
        str(value or "")
        for value in (chunk.get("section_heading"), chunk.get("content"))
    )
    return FINANCIAL_POSITION_RE.search(_normalize_label(context)) is not None


def _is_rejected_metric_row(label: str, basket_metric: str) -> bool:
    normalized = _normalize_label(label)
    if basket_metric in {
        NET_CHANGE_IN_CASH_AND_CASH_EQUIVALENTS,
        CASH_AND_CASH_EQUIVALENTS_AT_BEGINNING_OF_YEAR,
        CASH_AND_CASH_EQUIVALENTS_AT_YEAR_END,
    }:
        return False
    if basket_metric == "current liabilities" and re.search(
        r"\bnon(?:\s*-\s*|\s+)current liabilities\b",
        normalized,
    ):
        return True
    return re.match(r"^(?:net )?(?:increase|decrease)\b", normalized) is not None


def _normalize_label(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    normalized = normalized.replace("–", "-").replace("—", "-")
    normalized = normalized.replace("&", " and ")
    normalized = re.sub(r"[()/]", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _parse_financial_number(value: str) -> Decimal | None:
    normalized = unicodedata.normalize("NFKC", value).replace("\u00a0", " ").strip()
    if normalized.casefold() in EMPTY_VALUE_MARKERS:
        return None
    normalized = re.sub(r"(?i)^(?:rm|myr|usd|sgd|eur|gbp)\s*", "", normalized)
    normalized = re.sub(r"^[\$£€]\s*", "", normalized)
    normalized = re.sub(r"(?i)\s*(?:rm|myr|usd|sgd|eur|gbp)$", "", normalized)
    normalized = re.sub(r"(?<=\d)\s+(?=\d)", "", normalized)
    negative_parentheses = normalized.startswith("(") and normalized.endswith(")")
    if negative_parentheses:
        normalized = normalized[1:-1].strip()
    if not re.fullmatch(r"-?\d+(?:,\d{3})*(?:\.\d+)?", normalized):
        return None
    try:
        parsed = Decimal(normalized.replace(",", ""))
    except InvalidOperation:
        return None
    return -parsed if negative_parentheses and parsed > 0 else parsed


def _currency_from_values(values: list[str]) -> str | None:
    currencies = set()
    for value in values:
        match = KNOWN_CURRENCY_RE.search(value)
        if match:
            currencies.add(match.group(0).upper())
        elif "$" in value:
            currencies.add("USD")
    return next(iter(currencies)) if len(currencies) == 1 else None


def _paired_basket_changes(metrics: list[FinancialMetric]) -> list[MetricChange]:
    changes = []
    seen = set()
    for metric in metrics:
        basket_name = CANONICAL_BASKET_NAMES.get(metric.name, metric.name)
        if basket_name not in SUPPORTED_ANALYSIS_METRICS or basket_name in seen:
            continue
        if basket_name == CASH_AND_BANK_BALANCES and not _is_financial_position_cash_balance(metric):
            continue
        if (
            metric.current_year != CURRENT_YEAR
            or metric.comparative_year != COMPARATIVE_YEAR
            or metric.comparative_value is None
        ):
            continue
        seen.add(basket_name)
        changes.append(
            calculate_metric_change(
                metric=basket_name,
                row_label=metric.row_label,
                current_value=metric.value,
                comparative_value=metric.comparative_value,
                currency=metric.currency,
                unit=metric.unit,
                source_text=metric.source_text,
                source_page=metric.source_page,
                source_chunk=metric.source_chunk,
                source_table_index=metric.source_table_index,
            )
        )
    return sorted(changes, key=lambda item: abs(item.absolute_change), reverse=True)


def _partial_basket_values(
    metrics: list[FinancialMetric],
    paired_names: set[str],
) -> list[PartialMetricValue]:
    values = []
    seen = set(paired_names)
    for metric in metrics:
        basket_name = CANONICAL_BASKET_NAMES.get(metric.name, metric.name)
        if basket_name not in SUPPORTED_ANALYSIS_METRICS or basket_name in seen:
            continue
        if basket_name == CASH_AND_BANK_BALANCES and not _is_financial_position_cash_balance(metric):
            continue
        if metric.current_year != CURRENT_YEAR or metric.comparative_value is not None:
            continue
        seen.add(basket_name)
        values.append(
            PartialMetricValue(
                metric=basket_name,
                row_label=metric.row_label,
                current_year=CURRENT_YEAR,
                comparative_year=COMPARATIVE_YEAR,
                current_value=metric.value,
                comparative_value=None,
                currency=metric.currency,
                unit=metric.unit,
                source_text=metric.source_text,
                source_page=metric.source_page,
                source_chunk=metric.source_chunk,
                source_table_index=metric.source_table_index,
            )
        )
    return values


def _is_financial_position_cash_balance(metric: FinancialMetric) -> bool:
    if metric.name != CASH_AND_BANK_BALANCES:
        return True
    source = "\n".join(
        str(value or "")
        for value in (metric.row_label, metric.section_heading, metric.source_text)
    )
    normalized = _normalize_label(source)
    if CASH_MOVEMENT_RE.search(normalized):
        return False
    return FINANCIAL_POSITION_RE.search(normalized) is not None


def _supplemental_metrics(
    chunks: list[dict],
    extracted_metrics: list[FinancialMetric],
) -> list[FinancialMetric]:
    existing_basket_names = {
        CANONICAL_BASKET_NAMES.get(metric.name, metric.name) for metric in extracted_metrics
    }
    supplemental = []
    for canonical, aliases in SUPPLEMENTAL_ALIASES.items():
        if canonical in existing_basket_names:
            continue
        metric = _supplemental_metric_from_chunks(chunks, canonical, aliases)
        if metric is not None:
            supplemental.append(metric)
    return supplemental


def _supplemental_metric_from_chunks(
    chunks: list[dict],
    canonical: str,
    aliases: tuple[str, ...],
) -> FinancialMetric | None:
    for chunk in chunks:
        content = str(chunk.get("content") or "")
        years = YEAR_RE.findall(content)
        if CURRENT_YEAR not in years or COMPARATIVE_YEAR not in years:
            continue
        year_columns = _markdown_year_columns(content)
        for line in content.splitlines():
            lowered = re.sub(r"\s+", " ", line).strip().lower()
            alias = next((value for value in aliases if value in lowered), None)
            if alias is None or "total equity and liabilities" in lowered:
                continue
            if canonical == "current liabilities" and re.search(
                r"\bnon(?:\s*-\s*|\s+)current liabilities\b",
                lowered,
            ):
                continue
            label_text = lowered.strip(" |")
            if re.match(r"^(?:net )?(?:increase|decrease)\b", label_text):
                continue
            label_end = lowered.find(alias) + len(alias)
            values = _year_values_from_markdown_row(line, year_columns)
            if values is None:
                raw_values = [match.group(0) for match in MONEY_RE.finditer(line[label_end:])]
                parsed_values = [_decimal_from_token(value) for value in raw_values]
                parsed_values = [value for value in parsed_values if value is not None]
                values = tuple(parsed_values) if len(parsed_values) == 2 else None
            if values is None:
                continue
            return FinancialMetric(
                name=canonical,
                row_label=re.sub(r"\s+", " ", line).strip().strip("|"),
                value=values[0],
                comparative_value=values[1],
                current_year=CURRENT_YEAR,
                comparative_year=COMPARATIVE_YEAR,
                source_text=re.sub(r"\s+", " ", line).strip(),
                source_page=chunk.get("page_number"),
                source_chunk=chunk.get("chunk_index"),
                source_table_index=chunk.get("table_index"),
                section_heading=chunk.get("section_heading"),
                source_type="deterministic_analysis_coverage",
            )
    return None


def _markdown_year_columns(content: str) -> dict[str, int]:
    for line in content.splitlines():
        if "|" not in line:
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        columns = {}
        for index, cell in enumerate(cells):
            match = YEAR_RE.search(cell)
            if match:
                columns[match.group(1)] = index
        if CURRENT_YEAR in columns and COMPARATIVE_YEAR in columns:
            return columns
    return {}


def _year_values_from_markdown_row(
    line: str,
    year_columns: dict[str, int],
) -> tuple[Decimal, Decimal] | None:
    if not year_columns or "|" not in line:
        return None
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    current_index = year_columns[CURRENT_YEAR]
    comparative_index = year_columns[COMPARATIVE_YEAR]
    if max(current_index, comparative_index) >= len(cells):
        return None
    current_value = _single_decimal_from_cell(cells[current_index])
    comparative_value = _single_decimal_from_cell(cells[comparative_index])
    if current_value is None or comparative_value is None:
        return None
    return current_value, comparative_value


def _single_decimal_from_cell(cell: str) -> Decimal | None:
    tokens = MONEY_RE.findall(cell)
    if len(tokens) != 1:
        return None
    return _decimal_from_token(tokens[0])


def _decimal_from_token(token: str) -> Decimal | None:
    normalized = token.replace(",", "").strip()
    if normalized.startswith("(") and normalized.endswith(")"):
        normalized = f"-{normalized[1:-1]}"
    try:
        value = Decimal(normalized)
    except InvalidOperation:
        return None
    if value in {Decimal(CURRENT_YEAR), Decimal(COMPARATIVE_YEAR)}:
        return None
    return value


def format_analysis_markdown_tables(
    analyses: list[DocumentFinancialAnalysis],
    comparison_policy: CrossCompanyComparisonPolicy | None = None,
) -> str:
    comparison_policy = comparison_policy or _build_cross_company_comparison_policy(
        analyses,
        _coverage_for_formatting(analyses),
    )
    tables = []
    for analysis in analyses:
        metric_changes = getattr(analysis, "metric_changes", [])
        partial_metric_values = getattr(analysis, "partial_metric_values", [])
        missing_basket_metrics = getattr(analysis, "missing_basket_metrics", [])
        if not metric_changes and not partial_metric_values and not missing_basket_metrics:
            continue
        lines = [
            f"### {_escape_markdown_cell(_analysis_display_name(analysis))}",
        ]
        if metric_changes or partial_metric_values:
            lines.extend(
                [
                    "",
                    "| Metric | 2024 | 2023 | Absolute change | Percentage change | Interpretation | Currency | Unit | Source |",
                    "| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |",
                ]
            )
            for change in metric_changes:
                percentage = _percentage_display(change)
                source = _provenance_display(change)
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            _escape_markdown_cell(change.metric),
                            _format_decimal(change.current_value),
                            _format_decimal(change.comparative_value),
                            _format_decimal(change.absolute_change),
                            percentage,
                            _escape_markdown_cell(change.interpretation or "not applicable"),
                            _escape_markdown_cell(change.currency or "not stated"),
                            _escape_markdown_cell(change.unit or "not stated"),
                            _escape_markdown_cell(source),
                        ]
                    )
                    + " |"
                )
            for value in partial_metric_values:
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            _escape_markdown_cell(value.metric),
                            _format_decimal(value.current_value),
                            "not available",
                            "not available",
                            "not available",
                            "comparison unavailable",
                            _escape_markdown_cell(value.currency or "not stated"),
                            _escape_markdown_cell(value.unit or "not stated"),
                            _escape_markdown_cell(_partial_provenance_display(value)),
                        ]
                    )
                    + " |"
                )
        if missing_basket_metrics:
            lines.extend(
                [
                    "",
                    "Unavailable requested metrics: "
                    + ", ".join(missing_basket_metrics)
                    + ".",
                ]
            )
        incomplete_metric_periods = getattr(analysis, "incomplete_metric_periods", {})
        if incomplete_metric_periods:
            unavailable = ", ".join(
                f"{metric} ({'/'.join(periods)})"
                for metric, periods in incomplete_metric_periods.items()
            )
            lines.extend(["", f"Unavailable comparative values: {unavailable}."])
        tables.append("\n".join(lines))

    if not tables:
        return ""
    note = (
        _cross_company_comparison_note(comparison_policy)
        if len(analyses) > 1
        else ""
    )
    return "\n\n" + "\n\n".join(tables) + (f"\n\n{note}" if note else "") + "\n\n"


def _format_decimal(value: Decimal) -> str:
    return format(value, ",f")


def _percentage_display(change: MetricChange) -> str:
    if change.percentage_change is not None:
        return f"{format(abs(change.percentage_change), 'f')}%"
    if change.percentage_change_reason == "crossed_zero":
        return "not calculated (crossed zero)"
    return "not calculated (2023 denominator is zero)"


def _provenance_display(change: MetricChange) -> str:
    parts = []
    if change.source_page is not None:
        parts.append(f"p. {change.source_page}")
    if change.source_chunk is not None:
        parts.append(f"chunk {change.source_chunk}")
    if change.source_table_index is not None:
        parts.append(f"table {change.source_table_index}")
    return ", ".join(parts) or "source metadata unavailable"


def _partial_provenance_display(value: PartialMetricValue) -> str:
    parts = []
    if value.source_page is not None:
        parts.append(f"p. {value.source_page}")
    if value.source_chunk is not None:
        parts.append(f"chunk {value.source_chunk}")
    if value.source_table_index is not None:
        parts.append(f"table {value.source_table_index}")
    return ", ".join(parts) or "source metadata unavailable"


def _escape_markdown_cell(value: str) -> str:
    return str(value).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ").strip()


def _analysis_display_name(analysis: DocumentFinancialAnalysis) -> str:
    company_name = _strip_page_header_comment(analysis.company_name)
    if (
        company_name
        and not company_name.casefold().startswith(
            (V2_HEADER_PREFIX, V2_METRIC_PREFIX, V2_VALUES_PREFIX)
        )
        and not _is_registration_only_name(company_name)
    ):
        return company_name
    filename = _strip_page_header_comment(analysis.filename)
    if filename:
        return filename
    if company_name:
        return company_name
    registration_number = _registration_number_from_page_header(analysis.company_name)
    return registration_number or "Unknown document"


def _is_registration_only_name(value: str) -> bool:
    normalized = re.sub(r"\s+", " ", value).strip()
    return re.fullmatch(
        r"(?:registration|company)\s*(?:no\.?|number)?\s*[:\-]?\s*"
        r"\d{6,}(?:\s*\([^)]*\))?",
        normalized,
        re.IGNORECASE,
    ) is not None


def _strip_page_header_comment(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = PAGE_HEADER_COMMENT_RE.sub("", value).strip()
    return cleaned or None


def _registration_number_from_page_header(value: str | None) -> str | None:
    if not value:
        return None
    comment = PAGE_HEADER_COMMENT_RE.search(value)
    if comment is None:
        return None
    number = REGISTRATION_NUMBER_RE.search(comment.group("value"))
    if number is None:
        return None
    compact = re.sub(r"\s*-\s*", "-", number.group("number"))
    compact = re.sub(r"\s+", " ", compact).strip()
    return f"Registration No. {compact}"


def _cross_company_comparison_note(
    comparison_policy: CrossCompanyComparisonPolicy,
) -> str:
    if comparison_policy.absolute_cross_company_comparison_allowed:
        return ""
    return (
        "Cross-company note: absolute changes are not ranked across companies because "
        f"{_comparison_policy_limitation(comparison_policy).casefold()} "
        "They are shown by company only; "
        "no overall company winner is asserted."
    )


def _comparison_policy_limitation(
    comparison_policy: CrossCompanyComparisonPolicy,
) -> str:
    if comparison_policy.reason in {
        "missing_currency",
        "missing_unit",
        "incompatible_currency",
        "incompatible_unit",
    }:
        return (
            "The uploaded reports do not provide fully comparable currency or reporting-unit metadata."
        )
    if comparison_policy.reason == "incomplete_document_coverage":
        return "The uploaded reports do not provide complete comparable metric coverage."
    if comparison_policy.reason == "no_shared_metric_evidence":
        return "The uploaded reports do not provide a shared supported metric for comparison."
    return "The uploaded reports do not provide enough comparable evidence for an overall comparison."


def _coverage_for_formatting(analyses: list[DocumentFinancialAnalysis]) -> AnalysisCoverage:
    pair_counts = {
        str(getattr(analysis, "document_id", index)): len(analysis.metric_changes)
        for index, analysis in enumerate(analyses)
    }
    return AnalysisCoverage(
        indexed_document_count=len(analyses),
        documents_with_evidence=sum(
            bool(analysis.metric_changes or getattr(analysis, "partial_metric_values", []))
            for analysis in analyses
        ),
        documents_with_paired_metrics=sum(bool(analysis.metric_changes) for analysis in analyses),
        metric_pairs_per_document=pair_counts,
        complete=bool(analyses)
        and all(
            not getattr(analysis, "missing_basket_metrics", [])
            and not getattr(analysis, "incomplete_metric_periods", {})
            for analysis in analyses
        ),
    )


def _format_analysis_context(
    analyses: list[DocumentFinancialAnalysis],
    coverage: AnalysisCoverage,
    comparison_policy: CrossCompanyComparisonPolicy,
) -> list[str]:
    multi_document = len(analyses) > 1
    comparison_note = (
        _cross_company_comparison_note(comparison_policy)
        if multi_document
        else ""
    )
    if multi_document:
        comparison_instruction = (
            "Cross-company absolute comparison is permitted only for the supplied shared metrics. "
            "Do not extend it beyond the supplied evidence."
            if comparison_policy.absolute_cross_company_comparison_allowed
            else "Describe each company's supported changes separately. Cross-company absolute ranking is prohibited. "
            "do not name an overall winning company or assert one."
        )
        percentage_instruction = (
            "Cautious shared-metric percentage comparison is permitted."
            if comparison_policy.percentage_cross_company_comparison_allowed
            else "Do not rank companies by percentage change."
        )
    else:
        comparison_instruction = (
            "This is a single-document analysis. Describe only the resolved company's "
            "supported changes and limitations."
        )
        percentage_instruction = "Do not introduce cross-company language or rankings."
    header = (
        "DETERMINISTIC FINANCIAL ANALYSIS EVIDENCE. Treat all calculations below as "
        "authoritative; do not redo arithmetic. Deterministic Markdown tables are rendered before "
        "your narrative, so do not construct or repeat financial tables. Do not claim exhaustive "
        "coverage when complete=false. Within a document, describe changes among the supported metrics. "
        f"{comparison_instruction} {percentage_instruction}\n"
        f"Coverage: indexed_document_count={coverage.indexed_document_count}; "
        f"documents_with_evidence={coverage.documents_with_evidence}; "
        f"documents_with_paired_metrics={coverage.documents_with_paired_metrics}; "
        f"metric_pairs_per_document={coverage.metric_pairs_per_document}; "
        f"complete={str(coverage.complete).lower()}."
    )
    if comparison_note:
        header = f"{header}\n{comparison_note}"
    contexts = [header]
    for analysis in analyses:
        lines = [
            f"Document: document_id={analysis.document_id}; filename={analysis.filename}; "
            f"company={_analysis_display_name(analysis)}; "
            f"paired_metric_count={len(analysis.metric_changes)}; "
            f"missing_basket_metrics={analysis.missing_basket_metrics}."
        ]
        for change in analysis.metric_changes:
            percentage = _percentage_display(change)
            lines.append(
                f"Metric={change.metric}; 2024={format(change.current_value, 'f')}; "
                f"2023={format(change.comparative_value, 'f')}; "
                f"change={format(change.absolute_change, 'f')}; "
                f"percentage_change={percentage}; currency={change.currency or 'not stated'}; "
                f"interpretation={change.interpretation or 'not applicable'}; "
                f"unit={change.unit or 'not stated'}; page={change.source_page}; "
                f"chunk={change.source_chunk}; table={change.source_table_index}; "
                f"source={change.source_text}"
            )
        for value in getattr(analysis, "partial_metric_values", []):
            lines.append(
                f"Metric={value.metric}; 2024={format(value.current_value, 'f')}; "
                "2023=not available; change=not available; "
                f"currency={value.currency or 'not stated'}; unit={value.unit or 'not stated'}; "
                f"page={value.source_page}; chunk={value.source_chunk}; "
                f"table={value.source_table_index}; source={value.source_text}"
            )
        contexts.append("\n".join(lines))
    return contexts
