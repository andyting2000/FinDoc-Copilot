import json
import logging
import re
from dataclasses import dataclass
from html.parser import HTMLParser

from pydantic import ValidationError

from app.schemas.extraction import (
    FinancialExtractionData,
    FinancialMetric,
    LlmAssistedExtractionPayload,
    LlmExtractionField,
)
from app.services.llm_service import extract_financial_assistance_json
from app.services.observability import log_event


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MetricAlias:
    canonical: str
    patterns: tuple[str, ...]


class _HtmlFinancialTableParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables: list[list[list[str]]] = []
        self._table_depth = 0
        self._rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell_parts: list[str] | None = None

    def handle_starttag(self, tag: str, _attrs) -> None:
        if tag == "table":
            if self._table_depth == 0:
                self._rows = []
            self._table_depth += 1
        elif self._table_depth and tag == "tr":
            self._row = []
        elif self._table_depth and tag in {"th", "td"}:
            self._cell_parts = []

    def handle_data(self, data: str) -> None:
        if self._cell_parts is not None:
            self._cell_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._table_depth and tag in {"th", "td"} and self._cell_parts is not None:
            if self._row is not None:
                self._row.append(_clean_text_value(" ".join(self._cell_parts)))
            self._cell_parts = None
        elif self._table_depth and tag == "tr":
            if self._row and any(self._row):
                self._rows.append(self._row)
            self._row = None
        elif tag == "table" and self._table_depth:
            self._table_depth -= 1
            if self._table_depth == 0 and self._rows:
                self.tables.append(self._rows)
                self._rows = []


METRIC_ALIASES = [
    MetricAlias("cost of sales", ("cost of sales", "cost of revenue", "cost of goods sold")),
    MetricAlias("revenue", ("revenue", "revenues", "net sales", "sales", "turnover")),
    MetricAlias(
        "net income",
        (
            "net income",
            "net earnings",
            "net profit",
            "profit after tax",
            "profit after taxation",
            "profit / (loss) after tax",
            "profit / (loss) after taxation",
            "profit/(loss) after tax",
            "profit/(loss) after taxation",
            "loss after tax",
            "loss after taxation",
            "profit for the financial year",
            "profit for the year",
            "loss for the financial year",
            "loss for the year",
        ),
    ),
    MetricAlias(
        "profit before tax",
        (
            "profit before tax",
            "profit before taxation",
            "profit / (loss) before tax",
            "profit / (loss) before taxation",
            "profit/(loss) before tax",
            "profit/(loss) before taxation",
            "loss before tax",
            "loss before taxation",
        ),
    ),
    MetricAlias("total assets", ("total assets",)),
    MetricAlias("total liabilities", ("total liabilities",)),
    MetricAlias(
        "cash and cash equivalents",
        ("cash and cash equivalents", "cash equivalents", "cash and equivalents"),
    ),
    MetricAlias(
        "cash and bank balances",
        (
            "cash and bank balances",
            "cash and bank balance",
            "cash at bank",
            "bank balances",
            "bank balance",
        ),
    ),
    MetricAlias(
        "equity",
        (
            "total equity",
            "shareholders' equity",
            "shareholders equity",
            "stockholders' equity",
            "stockholders equity",
            "total shareholders' equity",
            "total stockholders' equity",
        ),
    ),
    MetricAlias("operating income", ("operating income", "income from operations")),
    MetricAlias(
        "earnings per share",
        ("earnings per share", "diluted earnings per share", "basic earnings per share", "eps"),
    ),
    MetricAlias("gross profit", ("gross profit",)),
    MetricAlias("trade receivables", ("trade receivables", "trade debtors")),
    MetricAlias("trade payables", ("trade payables", "trade creditors")),
    MetricAlias("other payables", ("other payables", "other payable")),
    MetricAlias("accruals", ("accruals", "accrued expenses")),
    MetricAlias("sundry payables", ("sundry payables", "sundry payable")),
    MetricAlias("borrowings", ("borrowings", "loans and borrowings")),
    MetricAlias(
        "amount due to director",
        ("amount due to director", "amount due to directors"),
    ),
    MetricAlias(
        "amount due from director",
        ("amount due from director", "amount due from directors"),
    ),
    MetricAlias("share capital", ("share capital",)),
    MetricAlias(
        "retained earnings",
        (
            "retained earnings",
            "retained profits",
            "accumulated profits",
            "accumulated losses",
        ),
    ),
]

METRIC_LABELS = [alias.canonical for alias in METRIC_ALIASES]

CURRENCY_MARKERS = [
    ("USD", ["usd", "us dollars", "u.s. dollars", "$"]),
    ("EUR", ["eur", "euro", "\u20ac"]),
    ("GBP", ["gbp", "pounds sterling", "\u00a3"]),
    ("SGD", ["sgd", "s$"]),
]

MONEY_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])([$€£]?\s*\(?-?\d[\d,]*(?:\.\d+)?\)?)(?!\s*%)"
)
UNIT_RE = re.compile(r"(?i)\b(thousands?|millions?|billions?|m|bn)\b")
HTML_TABLE_RE = re.compile(r"(?i)<table\b")
MARKDOWN_SEPARATOR_CELL_RE = re.compile(r"^:?-{3,}:?$")
TABLE_YEAR_CELL_RE = re.compile(r"\b((?:19|20)\d{2})\b")
MARKDOWN_HEADING_RE = re.compile(r"^\s*#{1,6}\s+(.+?)\s*$")
FINANCIAL_SECTION_GROUPS = (
    (
        "statement",
        (
            "statement of profit or loss",
            "statement of comprehensive income",
            "statement of financial position",
            "balance sheet",
            "statement of changes in equity",
            "statement of cash flows",
        ),
    ),
    ("notes", ("notes to the financial statements",)),
)
SCALAR_FIELDS = (
    "company_name",
    "reporting_period",
    "document_type",
    "currency",
    "unit_scale",
)
LLM_ASSIST_SCALAR_FIELDS = (
    "company_name",
    "reporting_period",
    "document_type",
)
LLM_REJECTED_FIELD_NAMES = ("currency", "unit_scale", "metrics")
DOCUMENT_TYPES = {
    "annual_report",
    "quarterly_report",
    "income_statement",
    "balance_sheet",
    "cash_flow_statement",
}
LLM_SOURCE_PREFIX = "LLM-assisted extraction: "


def extract_financial_data_from_text(text: str) -> tuple[FinancialExtractionData, str]:
    return extract_financial_data_from_chunks(
        [
            {
                "content": text,
                "chunk_index": None,
                "page_number": None,
                "char_start": None,
                "char_end": None,
            }
        ]
    )


def extract_financial_data_from_chunks(
    chunks: list[dict],
    use_llm_assist: bool = False,
) -> tuple[FinancialExtractionData, str]:
    text = "\n".join(chunk.get("content", "") for chunk in chunks)
    prepared_chunks = _chunks_with_inherited_section_headings(chunks)
    data = FinancialExtractionData(
        company_name=_extract_company_name(text),
        reporting_period=_extract_reporting_period(text),
        document_type=_extract_document_type(text),
        currency=_extract_currency(text),
        unit_scale=_extract_unit_scale(text),
        metrics=_extract_metrics_from_chunks(prepared_chunks, text),
    )
    if use_llm_assist:
        data = _merge_llm_assisted_data(data, prepared_chunks, text)
    status = "succeeded" if _has_core_fields(data) else "partial"
    return data, status


def _merge_llm_assisted_data(
    deterministic_data: FinancialExtractionData,
    chunks: list[dict],
    text: str,
) -> FinancialExtractionData:
    missing_fields = _missing_llm_scalar_fields(deterministic_data)
    missing_metrics = _missing_metric_names(deterministic_data)
    deterministic_fields = _deterministic_field_summary(deterministic_data)
    log_event(
        logger,
        "extraction.llm_assist.evaluate",
        deterministic_fields=deterministic_fields,
        unresolved_fields=missing_fields,
        unresolved_metrics=missing_metrics,
    )
    if not missing_fields and not missing_metrics:
        return deterministic_data

    try:
        ordered_chunks = _ordered_llm_context_chunks(chunks)
        context_chunks = [chunk.get("content", "") for chunk in ordered_chunks]
        raw = extract_financial_assistance_json(
            context_chunks,
            missing_fields,
            missing_metrics,
        )
        payload = json.loads(raw)
    except (TypeError, json.JSONDecodeError, RuntimeError):
        log_event(
            logger,
            "extraction.llm_assist.failed",
            deterministic_fields=deterministic_fields,
            unresolved_fields=missing_fields,
            unresolved_metrics=missing_metrics,
        )
        return deterministic_data

    if not isinstance(payload, dict):
        log_event(
            logger,
            "extraction.llm_assist.rejected",
            deterministic_fields=deterministic_fields,
            unresolved_fields=missing_fields,
            unresolved_metrics=missing_metrics,
            reason="non_object_payload",
        )
        return deterministic_data

    parsed_payload, repair_actions = _parse_llm_assistance_payload(payload)
    if parsed_payload is None:
        log_event(
            logger,
            "extraction.llm_assist.rejected",
            deterministic_fields=deterministic_fields,
            unresolved_fields=missing_fields,
            unresolved_metrics=missing_metrics,
            reason="schema_validation_failed",
        )
        return deterministic_data

    merged = deterministic_data.model_copy(deep=True)
    accepted_fields = []
    rejected_fields = []
    accepted_metrics = []
    rejected_metric_count = 0
    for field in missing_fields:
        llm_field = getattr(parsed_payload.document_meta, field)
        value = _safe_scalar_field_value(field, llm_field, text)
        if value is not None:
            setattr(merged, field, value)
            accepted_fields.append(field)
        elif _llm_field_has_unaccepted_value(llm_field):
            rejected_fields.append(field)

    existing_metric_names = {metric.name for metric in merged.metrics}
    for raw_metric in parsed_payload.metrics:
        metric = _safe_llm_metric(_metric_candidate_to_legacy_dict(raw_metric), text, chunks)
        if metric is None:
            rejected_metric_count += 1
            continue
        if metric.name in existing_metric_names or metric.name not in missing_metrics:
            rejected_metric_count += 1
            continue
        merged.metrics.append(metric)
        existing_metric_names.add(metric.name)
        accepted_metrics.append(metric.name)

    rejected_fields.extend(
        field
        for field in LLM_REJECTED_FIELD_NAMES
        if field != "metrics" and payload.get(field) not in (None, "", [], {})
    )
    returned_fields = sorted(str(field) for field in payload.keys())
    log_event(
        logger,
        "extraction.llm_assist.result",
        deterministic_fields=deterministic_fields,
        unresolved_fields=missing_fields,
        unresolved_metrics=missing_metrics,
        returned_fields=returned_fields,
        accepted_fields=accepted_fields,
        accepted_metrics=accepted_metrics,
        rejected_fields=sorted(set(rejected_fields)),
        rejected_metric_count=rejected_metric_count,
        repair_actions=repair_actions,
        issue_count=len(parsed_payload.issues),
        warning_count=len(parsed_payload.warnings),
    )

    try:
        return FinancialExtractionData.model_validate(merged.model_dump())
    except ValueError:
        log_event(
            logger,
            "extraction.llm_assist.rejected",
            deterministic_fields=deterministic_fields,
            unresolved_fields=missing_fields,
            unresolved_metrics=missing_metrics,
            reason="validation_failed",
        )
        return deterministic_data


def _parse_llm_assistance_payload(
    payload: dict,
) -> tuple[LlmAssistedExtractionPayload | None, list[str]]:
    normalized = _normalize_llm_payload_shape(payload)
    try:
        return LlmAssistedExtractionPayload.model_validate(normalized), []
    except ValidationError as first_error:
        repaired, repair_actions = _repair_llm_payload(normalized, first_error)
        if not repair_actions:
            return None, []
        try:
            return LlmAssistedExtractionPayload.model_validate(repaired), repair_actions
        except ValidationError:
            return None, repair_actions


def _normalize_llm_payload_shape(payload: dict) -> dict:
    if any(key in payload for key in ("document_meta", "warnings", "issues", "provenance")):
        normalized = dict(payload)
        normalized.setdefault("document_meta", {})
        normalized.setdefault("metrics", payload.get("candidate_metrics", []))
        normalized["metrics"] = _normalize_llm_metric_payloads(normalized.get("metrics"))
        normalized.setdefault("warnings", [])
        normalized.setdefault("issues", [])
        normalized.setdefault("provenance", {})
        normalized.pop("candidate_metrics", None)
        return normalized

    document_meta = {
        field: _field_from_legacy_value(payload.get(field))
        for field in ("company_name", "reporting_period", "document_type", "currency", "unit_scale")
    }
    return {
        "document_meta": document_meta,
        "metrics": _normalize_llm_metric_payloads(
            payload.get("candidate_metrics", payload.get("metrics", []))
        ),
        "warnings": [],
        "issues": [],
        "provenance": {},
    }


def _normalize_llm_metric_payloads(metrics) -> list:
    if not isinstance(metrics, list):
        return metrics
    normalized = []
    for metric in metrics:
        if not isinstance(metric, dict):
            normalized.append(metric)
            continue
        item = dict(metric)
        if "evidence_excerpt" not in item and "source_text" in item:
            item["evidence_excerpt"] = item.pop("source_text")
        normalized.append(item)
    return normalized


def _field_from_legacy_value(value) -> dict:
    if value in (None, ""):
        return {"value": None, "status": "missing"}
    return {"value": str(value), "status": "found", "evidence_excerpt": str(value)}


def _repair_llm_payload(payload: dict, error: ValidationError) -> tuple[dict, list[str]]:
    repaired = dict(payload)
    actions = []
    errors = error.errors()
    if len(errors) > 4:
        return repaired, actions

    metric_indexes_to_drop = set()
    for item in errors:
        location = item.get("loc", ())
        error_type = str(item.get("type", ""))
        if error_type == "extra_forbidden":
            if _drop_extra_field(repaired, location):
                actions.append(f"dropped_extra:{'.'.join(map(str, location))}")
            continue
        if location and location[0] == "metrics" and isinstance(location[1] if len(location) > 1 else None, int):
            metric_indexes_to_drop.add(location[1])
            continue
        if location and location[0] == "document_meta" and len(location) >= 3:
            field_name = location[1]
            field_payload = repaired.get("document_meta", {}).get(field_name)
            if isinstance(field_payload, dict):
                field_payload["value"] = None
                field_payload["status"] = "missing"
                field_payload["evidence_excerpt"] = None
                actions.append(f"cleared_invalid_meta:{field_name}")

    metrics = repaired.get("metrics")
    if isinstance(metrics, list):
        for index in sorted(metric_indexes_to_drop, reverse=True):
            if 0 <= index < len(metrics):
                metrics.pop(index)
                actions.append(f"dropped_invalid_metric:{index}")

    return repaired, actions


def _drop_extra_field(payload: dict, location: tuple) -> bool:
    if not location:
        return False
    target = payload
    for segment in location[:-1]:
        if isinstance(target, dict):
            target = target.get(segment)
        elif isinstance(target, list) and isinstance(segment, int) and 0 <= segment < len(target):
            target = target[segment]
        else:
            return False
    if isinstance(target, dict) and location[-1] in target:
        target.pop(location[-1], None)
        return True
    return False


def _extract_company_name(text: str) -> str | None:
    explicit = re.search(
        r"(?im)^\s*(?:company(?: name)?|issuer|registrant)\s*[:\-]\s*(.+?)\s*$",
        text,
    )
    if explicit:
        return _clean_text_value(explicit.group(1))

    for line in text.splitlines():
        cleaned = _clean_text_value(line)
        if (
            not cleaned
            or cleaned.startswith("--- Page")
            or re.fullmatch(r"<!--\s*pageheader\s*=.*?-->", cleaned, re.IGNORECASE)
        ):
            continue
        if any(label in cleaned.lower() for label in METRIC_LABELS):
            continue
        if len(cleaned) <= 120:
            return cleaned
    return None


def _extract_reporting_period(text: str) -> str | None:
    patterns = [
        r"(?i)(?:for the\s+)?(?:fiscal\s+)?(?:year|quarter|period)\s+ended\s+([A-Z][A-Za-z]+\s+\d{1,2},\s+\d{4})",
        r"(?i)(?:for the\s+)?(?:fiscal\s+)?(?:year|quarter|period)\s+ended\s+(\d{1,2}/\d{1,2}/\d{2,4})",
        r"(?i)\b(FY\s*\d{4})\b",
        r"(?i)\b(fiscal\s+year\s+\d{4})\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return _clean_text_value(match.group(1))
    return None


def _extract_document_type(text: str) -> str | None:
    lowered = text.lower()
    if "form 10-k" in lowered or "annual report" in lowered:
        return "annual_report"
    if "form 10-q" in lowered or "quarterly report" in lowered:
        return "quarterly_report"
    if "income statement" in lowered:
        return "income_statement"
    if "balance sheet" in lowered or "statements of financial position" in lowered:
        return "balance_sheet"
    if "cash flow statement" in lowered:
        return "cash_flow_statement"
    return None


def _extract_currency(text: str) -> str | None:
    lowered = text.lower()
    for currency, markers in CURRENCY_MARKERS:
        if any(marker in lowered for marker in markers):
            return currency
    return None


def _extract_unit_scale(text: str) -> str | None:
    patterns = [
        r"(?i)\b(?:amounts|figures|dollars|usd|u\.s\. dollars)\s+(?:are\s+)?(?:in|presented in)\s+(thousands|millions|billions)\b",
        r"(?i)\b\$\s+in\s+(thousands|millions|billions)\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return _normalize_unit(match.group(1))
    return None


def _extract_metrics_from_chunks(chunks: list[dict], text: str) -> list[FinancialMetric]:
    metrics = _extract_table_metrics_from_chunks(chunks, text)
    seen = {metric.name for metric in metrics}
    currency = _extract_currency(text)
    unit_scale = _extract_unit_scale(text)

    for chunk in chunks:
        if _is_table_chunk(chunk):
            continue
        for line_info in _chunk_line_infos(chunk):
            metric = _metric_from_line(line_info, chunk, currency, unit_scale)
            if metric is None or metric.name in seen:
                continue
            seen.add(metric.name)
            metrics.append(metric)

    return metrics


def _chunks_with_inherited_section_headings(chunks: list[dict]) -> list[dict]:
    prepared = []
    section_heading = None
    for chunk in chunks:
        prepared_chunk = dict(chunk)
        explicit_heading = _clean_text_value(str(chunk.get("section_heading") or ""))
        detected_heading = _heading_from_chunk(chunk)
        if explicit_heading:
            section_heading = explicit_heading
        elif detected_heading:
            section_heading = detected_heading
        if section_heading and not explicit_heading:
            prepared_chunk["section_heading"] = section_heading
        prepared.append(prepared_chunk)
    return prepared


def _heading_from_chunk(chunk: dict) -> str | None:
    content = str(chunk.get("content") or "")
    for line in content.splitlines():
        match = MARKDOWN_HEADING_RE.match(line)
        if match:
            return _clean_text_value(match.group(1))
        if line.strip():
            break
    return None


def _extract_table_metrics_from_chunks(
    chunks: list[dict],
    text: str,
) -> list[FinancialMetric]:
    metrics = []
    seen = set()
    default_currency = _extract_currency(text)
    default_unit = _extract_unit_scale(text)

    table_chunks = [chunk for chunk in chunks if _is_table_chunk(chunk)]
    table_chunks.sort(key=_table_chunk_sort_key)
    for chunk in table_chunks:
        for rows in _table_rows_from_chunk(chunk):
            year_columns = _table_year_columns(rows)
            table_text = "\n".join(" | ".join(row) for row in rows)
            currency = _extract_currency(table_text) or default_currency
            unit = _extract_unit_scale(table_text) or default_unit
            for row in rows:
                metric = _metric_from_table_row(
                    row,
                    chunk,
                    year_columns,
                    currency,
                    unit,
                )
                if metric is None or metric.name in seen:
                    continue
                seen.add(metric.name)
                metrics.append(metric)
    return metrics


def _table_chunk_sort_key(chunk: dict) -> tuple:
    heading = str(chunk.get("section_heading") or "").casefold()
    section_priority = len(FINANCIAL_SECTION_GROUPS)
    for priority, (_group, patterns) in enumerate(FINANCIAL_SECTION_GROUPS):
        if any(pattern in heading for pattern in patterns):
            section_priority = priority
            break
    return (
        section_priority,
        _sort_nullable_int(chunk.get("page_number")),
        _sort_nullable_int(chunk.get("chunk_index")),
    )


def _is_table_chunk(chunk: dict) -> bool:
    content = str(chunk.get("content") or "")
    return (
        chunk.get("source_type") == "table"
        or HTML_TABLE_RE.search(content) is not None
        or _contains_markdown_table(content)
    )


def _contains_markdown_table(content: str) -> bool:
    for line in content.splitlines():
        cells = _markdown_cells(line)
        if cells and all(MARKDOWN_SEPARATOR_CELL_RE.fullmatch(cell) for cell in cells):
            return True
    return False


def _table_rows_from_chunk(chunk: dict) -> list[list[list[str]]]:
    content = str(chunk.get("content") or "")
    if HTML_TABLE_RE.search(content):
        parser = _HtmlFinancialTableParser()
        parser.feed(content)
        parser.close()
        return parser.tables

    markdown_rows = _markdown_table_rows(content)
    return [markdown_rows] if markdown_rows else []


def _markdown_table_rows(content: str) -> list[list[str]]:
    rows = []
    separator_found = False
    for line in content.splitlines():
        cells = _markdown_cells(line)
        if not cells:
            continue
        if all(MARKDOWN_SEPARATOR_CELL_RE.fullmatch(cell) for cell in cells):
            separator_found = True
            continue
        rows.append(cells)
    return rows if separator_found else []


def _markdown_cells(line: str) -> list[str]:
    stripped = line.strip()
    if "|" not in stripped:
        return []
    return [
        re.sub(r"\s+", " ", cell).strip()
        for cell in stripped.strip("|").split("|")
    ]


def _table_year_columns(rows: list[list[str]]) -> list[tuple[int, str]]:
    columns = {}
    for row in rows:
        if _metric_label_cell(row) is not None:
            break
        for index, cell in enumerate(row):
            cleaned = _clean_text_value(cell)
            match = TABLE_YEAR_CELL_RE.search(cleaned)
            if match:
                columns[index] = match.group(1)
    return sorted(columns.items(), key=lambda item: int(item[1]), reverse=True)


def _metric_from_table_row(
    row: list[str],
    chunk: dict,
    year_columns: list[tuple[int, str]],
    default_currency: str | None,
    default_unit: str | None,
) -> FinancialMetric | None:
    label_cell = _metric_label_cell(row)
    if label_cell is None:
        return None
    label_index, row_label, alias = label_cell
    values = {
        index: _single_money_value(cell)
        for index, cell in enumerate(row)
        if index > label_index
    }
    values = {index: value for index, value in values.items() if value is not None}
    if not values:
        return None

    current_year = None
    comparative_year = None
    comparative_value = None
    if year_columns:
        current_column, current_year = year_columns[0]
        raw_value = values.get(current_column)
        if raw_value is None:
            return None
        if len(year_columns) > 1:
            comparative_column, comparative_year = year_columns[1]
            comparative_value = values.get(comparative_column)
    elif len(values) == 1:
        raw_value = next(iter(values.values()))
    else:
        return None

    row_text = " | ".join(row)
    return FinancialMetric(
        name=alias.canonical,
        value=raw_value,
        comparative_value=comparative_value,
        current_year=current_year,
        comparative_year=comparative_year,
        row_label=row_label,
        currency=_currency_from_symbol(raw_value) or default_currency,
        unit=default_unit,
        source_text=row_text,
        source_page=chunk.get("page_number"),
        source_chunk=chunk.get("chunk_index"),
        source_char_start=chunk.get("char_start"),
        source_char_end=chunk.get("char_end"),
        source_table_index=chunk.get("table_index"),
        section_heading=chunk.get("section_heading"),
        source_type="deterministic_table",
    )


def _metric_label_cell(row: list[str]) -> tuple[int, str, MetricAlias] | None:
    for index, cell in enumerate(row):
        cleaned = _clean_text_value(cell)
        if not cleaned:
            continue
        alias = _match_metric_label(cleaned)
        if alias is not None:
            return index, cleaned, alias
    return None


def _single_money_value(cell: str) -> str | None:
    matches = [
        match
        for match in MONEY_TOKEN_RE.finditer(cell)
        if not _is_percent_or_partial_number(cell, match)
    ]
    if len(matches) != 1:
        return None
    raw_value = matches[0].group(1).replace(" ", "")
    return None if _looks_like_year(raw_value) else raw_value


def _missing_scalar_fields(data: FinancialExtractionData) -> list[str]:
    return [field for field in SCALAR_FIELDS if not getattr(data, field)]


def _missing_llm_scalar_fields(data: FinancialExtractionData) -> list[str]:
    return [field for field in LLM_ASSIST_SCALAR_FIELDS if not getattr(data, field)]


def _missing_metric_names(data: FinancialExtractionData) -> list[str]:
    existing = {metric.name for metric in data.metrics}
    return [name for name in METRIC_LABELS if name not in existing]


def _deterministic_field_summary(data: FinancialExtractionData) -> list[str]:
    fields = [field for field in SCALAR_FIELDS if getattr(data, field)]
    fields.extend(f"metric:{metric.name}" for metric in data.metrics)
    return fields


def _ordered_llm_context_chunks(chunks: list[dict]) -> list[dict]:
    def sort_key(index_and_chunk: tuple[int, dict]) -> tuple:
        index, chunk = index_and_chunk
        return (
            _sort_nullable_int(chunk.get("page_number")),
            _sort_nullable_int(chunk.get("chunk_index")),
            _sort_nullable_int(chunk.get("char_start")),
            index,
        )

    return [chunk for _index, chunk in sorted(enumerate(chunks), key=sort_key)]


def _sort_nullable_int(value) -> tuple[int, int]:
    return (1, 0) if value is None else (0, int(value))


def _safe_scalar_value(field: str, value, text: str) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = _clean_text_value(value)
    if not cleaned:
        return None

    if field == "document_type":
        normalized = cleaned.lower().strip()
        return normalized if normalized in DOCUMENT_TYPES else None
    if field == "currency":
        normalized = cleaned.upper()
        if _currency_supported_by_context(normalized, text):
            return normalized
        return None
    if field == "unit_scale":
        normalized = _normalize_unit(cleaned)
        if normalized and _unit_supported_by_context(normalized, text):
            return normalized
        return None
    if _value_supported_by_context(cleaned, text):
        return cleaned
    return None


def _safe_scalar_field_value(
    field: str,
    llm_field: LlmExtractionField,
    text: str,
) -> str | None:
    if llm_field.status != "found":
        return None
    evidence = llm_field.evidence_excerpt
    if evidence and not _value_supported_by_context(evidence, text):
        return None
    return _safe_scalar_value(field, llm_field.value, text)


def _llm_field_has_unaccepted_value(llm_field: LlmExtractionField) -> bool:
    return llm_field.value not in (None, "") or llm_field.status == "conflicting"


def _metric_candidate_to_legacy_dict(raw_metric) -> dict:
    return {
        "name": raw_metric.name,
        "value": raw_metric.value,
        "currency": raw_metric.currency,
        "unit": raw_metric.unit,
        "source_text": raw_metric.evidence_excerpt,
    }


def _safe_llm_metric(raw_metric, text: str, chunks: list[dict]) -> FinancialMetric | None:
    if not isinstance(raw_metric, dict):
        return None
    canonical_name = _canonical_metric_name(raw_metric.get("name"))
    if canonical_name is None:
        return None
    source_text = _clean_text_value(str(raw_metric.get("source_text") or ""))
    if not source_text or not _value_supported_by_context(source_text, text):
        return None

    value = raw_metric.get("value")
    if isinstance(value, float):
        return None
    value_text = str(value).strip() if value is not None else ""
    if not value_text or not _metric_value_supported_by_context(value_text, source_text):
        return None

    source_chunk = _source_chunk_for_text(source_text, chunks)
    source_line = _source_line_for_text(source_text, source_chunk) if source_chunk else None
    try:
        return FinancialMetric(
            name=canonical_name,
            value=value_text,
            currency=_safe_metric_currency(raw_metric.get("currency"), text),
            unit=_safe_metric_unit(raw_metric.get("unit"), text),
            source_text=f"{LLM_SOURCE_PREFIX}{source_text}",
            source_page=source_chunk.get("page_number") if source_chunk else None,
            source_chunk=source_chunk.get("chunk_index") if source_chunk else None,
            source_char_start=source_chunk.get("char_start") if source_chunk else None,
            source_char_end=source_chunk.get("char_end") if source_chunk else None,
            source_line_index=source_line.get("line_index") if source_line else None,
            source_line_text=source_line.get("text") if source_line else None,
            source_type="llm_assisted",
        )
    except ValueError:
        return None


def _canonical_metric_name(value) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = _clean_text_value(value).lower()
    for alias in METRIC_ALIASES:
        if cleaned == alias.canonical or cleaned in alias.patterns:
            return alias.canonical
    return None


def _safe_metric_currency(value, text: str) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    normalized = value.strip().upper()
    return normalized if _currency_supported_by_context(normalized, text) else None


def _safe_metric_unit(value, text: str) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    normalized = _normalize_unit(value)
    return normalized if normalized and _unit_supported_by_context(normalized, text) else None


def _source_chunk_for_text(source_text: str, chunks: list[dict]) -> dict | None:
    normalized_source = _normalize_evidence(source_text)
    for chunk in chunks:
        if normalized_source in _normalize_evidence(chunk.get("content", "")):
            return chunk
    return None


def _source_line_for_text(source_text: str, chunk: dict | None) -> dict | None:
    if not chunk:
        return None
    normalized_source = _normalize_evidence(source_text)
    for line_info in _chunk_line_infos(chunk):
        if normalized_source in _normalize_evidence(line_info.get("text", "")):
            return line_info
    return None


def _value_supported_by_context(value: str, text: str) -> bool:
    return _normalize_evidence(value) in _normalize_evidence(text)


def _metric_value_supported_by_context(value: str, source_text: str) -> bool:
    return _normalize_money_text(value) in _normalize_money_text(source_text)


def _currency_supported_by_context(currency: str, text: str) -> bool:
    lowered = text.lower()
    markers = {
        "USD": ("usd", "us dollars", "u.s. dollars", "$"),
        "EUR": ("eur", "euro", "\u20ac"),
        "GBP": ("gbp", "pounds sterling", "\u00a3"),
        "SGD": ("sgd", "s$"),
    }
    return any(marker in lowered for marker in markers.get(currency, (currency.lower(),)))


def _unit_supported_by_context(unit: str, text: str) -> bool:
    lowered = text.lower()
    markers = {
        "unit": ("unit", "actual amounts"),
        "thousand": ("thousand", "thousands"),
        "million": ("million", "millions", " m "),
        "billion": ("billion", "billions", "bn"),
    }
    return any(marker in lowered for marker in markers.get(unit, (unit,)))


def _normalize_evidence(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def _normalize_money_text(value: str) -> str:
    return re.sub(r"[^0-9.\-()]", "", value)


def _chunk_line_infos(chunk: dict) -> list[dict]:
    line_spans = chunk.get("line_spans")
    if isinstance(line_spans, list) and line_spans:
        infos = []
        for fallback_index, span in enumerate(line_spans):
            if not isinstance(span, dict):
                continue
            text = _clean_text_value(str(span.get("text") or ""))
            if not text:
                continue
            infos.append(
                {
                    "text": text,
                    "line_index": span.get("line_index"),
                    "line_start": span.get("start"),
                    "line_end": span.get("end"),
                    "fallback_index": fallback_index,
                }
            )
        if infos:
            return infos

    infos = []
    for fallback_index, line in enumerate(str(chunk.get("content", "")).splitlines()):
        text = _clean_text_value(line)
        if not text:
            continue
        infos.append(
            {
                "text": text,
                "line_index": None,
                "line_start": None,
                "line_end": None,
                "fallback_index": fallback_index,
            }
        )
    return infos


def _metric_from_line(
    line_info: dict,
    chunk: dict,
    default_currency: str | None,
    default_unit: str | None,
) -> FinancialMetric | None:
    line = str(line_info.get("text") or "")
    cleaned_line = _clean_text_value(line)
    if not cleaned_line:
        return None

    label = _match_metric_label(cleaned_line)
    if label is None:
        return None

    value_match = _first_value_after_label(cleaned_line, label)
    if value_match is None:
        return None

    raw_value = value_match.group(1).replace(" ", "")
    lowered = cleaned_line.lower()
    label_start = min(
        lowered.find(pattern)
        for pattern in label.patterns
        if lowered.find(pattern) >= 0
    )
    label_end = min(
        label_start + len(pattern)
        for pattern in label.patterns
        if lowered.find(pattern) == label_start
    )
    unit_match = UNIT_RE.search(cleaned_line, label_end + value_match.end())
    unit = _normalize_unit(unit_match.group(1)) if unit_match else default_unit

    return FinancialMetric(
        name=label.canonical,
        value=raw_value,
        currency=_currency_from_symbol(raw_value) or default_currency,
        unit=unit,
        source_text=cleaned_line,
        source_page=chunk.get("page_number"),
        source_chunk=chunk.get("chunk_index"),
        source_char_start=chunk.get("char_start"),
        source_char_end=chunk.get("char_end"),
        source_line_index=line_info.get("line_index"),
        source_line_text=cleaned_line,
        section_heading=chunk.get("section_heading"),
        source_type="deterministic_line",
    )


def _match_metric_label(line: str) -> MetricAlias | None:
    lowered = line.lower()
    for alias in METRIC_ALIASES:
        for pattern in alias.patterns:
            if re.search(rf"\b{re.escape(pattern)}\b", lowered):
                if _is_excluded_metric_label(lowered, alias):
                    continue
                return alias
    return None


def _is_excluded_metric_label(lowered: str, alias: MetricAlias) -> bool:
    normalized = re.sub(r"\s+", " ", lowered).strip()
    if not normalized:
        return True

    if any(
        phrase in normalized
        for phrase in (
            "statement of changes in equity",
            "statement of financial position",
            "statement of comprehensive income",
            "statement of profit or loss",
            "equity and liabilities",
            "total equity and liabilities",
        )
    ):
        return True

    if alias.canonical in {
        "cash and cash equivalents",
        "cash and bank balances",
        "other payables",
        "trade payables",
        "trade receivables",
        "amount due to director",
        "amount due from director",
        "share capital",
        "retained earnings",
    }:
        if re.search(r"^(?:net\s+)?(?:increase|decrease)\b", normalized):
            return True
        if normalized.startswith("proceeds from "):
            return True
        if " at beginning of " in normalized or " at end of " in normalized:
            return True

    return False


def _first_value_after_label(line: str, label: MetricAlias) -> re.Match | None:
    lowered = line.lower()
    starts = [
        lowered.find(pattern)
        for pattern in label.patterns
        if lowered.find(pattern) >= 0
    ]
    if not starts:
        return None
    search_start = min(starts)
    label_end = min(
        search_start + len(pattern)
        for pattern in label.patterns
        if lowered.find(pattern) == search_start
    )
    tail = line[label_end:]
    for match in MONEY_TOKEN_RE.finditer(tail):
        if _is_percent_or_partial_number(tail, match):
            continue
        if re.search(r"(?i)\bnote\s*$", tail[:match.start()].rstrip()):
            continue
        token = match.group(1).replace(" ", "")
        if _looks_like_year(token) and len(MONEY_TOKEN_RE.findall(tail)) > 1:
            continue
        return match
    return None


def _is_percent_or_partial_number(text: str, match: re.Match) -> bool:
    if match.end() < len(text) and text[match.end()].isdigit():
        return True
    return text[match.end():].lstrip().startswith("%")


def _looks_like_year(token: str) -> bool:
    normalized = token.strip("()").replace(",", "")
    return normalized.isdigit() and 1900 <= int(normalized) <= 2100


def _currency_from_symbol(value: str) -> str | None:
    if "$" in value:
        return "USD"
    if "\u20ac" in value:
        return "EUR"
    if "\u00a3" in value:
        return "GBP"
    return None


def _normalize_unit(value: str | None) -> str | None:
    if not value:
        return None
    normalized = value.lower().replace(" ", "")
    if normalized in {"thousands", "thousand"}:
        return "thousand"
    if normalized in {"millions", "million", "m"}:
        return "million"
    if normalized in {"billions", "billion", "bn"}:
        return "billion"
    return normalized


def _has_core_fields(data: FinancialExtractionData) -> bool:
    return bool(
        data.company_name
        and data.reporting_period
        and data.document_type
        and data.currency
        and data.metrics
    )


def _clean_text_value(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip(" :-\t")
