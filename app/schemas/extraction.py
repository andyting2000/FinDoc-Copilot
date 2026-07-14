from decimal import Decimal, InvalidOperation
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator


ExtractionStatus = Literal["succeeded", "partial", "failed"]
ExtractionFieldStatus = Literal["found", "missing", "conflicting"]


class FinancialMetric(BaseModel):
    name: str
    value: Decimal
    comparative_value: Decimal | None = None
    current_year: str | None = None
    comparative_year: str | None = None
    row_label: str | None = None
    currency: str | None = None
    unit: str | None = None
    source_text: str
    source_page: int | None = None
    source_chunk: int | None = None
    source_char_start: int | None = None
    source_char_end: int | None = None
    source_line_index: int | None = None
    source_line_text: str | None = None
    source_table_index: int | None = None
    section_heading: str | None = None
    source_type: str | None = None

    @field_validator("value", "comparative_value", mode="before")
    @classmethod
    def parse_decimal_value(cls, value):
        if value is None:
            return None
        if isinstance(value, float):
            raise ValueError("Financial metric values must not use binary floats.")
        if isinstance(value, Decimal):
            return value
        if isinstance(value, int):
            return Decimal(value)
        if isinstance(value, str):
            normalized = value.strip().replace(",", "")
            if normalized.startswith("(") and normalized.endswith(")"):
                normalized = f"-{normalized[1:-1]}"
            for symbol in ["$", "€", "£"]:
                normalized = normalized.replace(symbol, "")
            try:
                return Decimal(normalized)
            except InvalidOperation as exc:
                raise ValueError("Financial metric value must be Decimal-compatible.") from exc
        raise ValueError("Financial metric value must be Decimal-compatible.")

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, value: str | None) -> str | None:
        return value.upper() if value else None

    @field_serializer("value", "comparative_value")
    def serialize_decimal_value(self, value: Decimal | None) -> str | None:
        return format(value, "f") if value is not None else None


class FinancialExtractionData(BaseModel):
    company_name: str | None = None
    reporting_period: str | None = None
    document_type: str | None = None
    currency: str | None = None
    unit_scale: str | None = None
    metrics: list[FinancialMetric] = Field(default_factory=list)

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, value: str | None) -> str | None:
        return value.upper() if value else None


class FinancialExtractionSnapshot(BaseModel):
    document_id: str
    status: ExtractionStatus
    data: FinancialExtractionData | None = None
    error_message: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


class FinancialExtractionResponse(BaseModel):
    extraction: FinancialExtractionSnapshot


class LlmExtractionField(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: str | None = None
    status: ExtractionFieldStatus = "missing"
    evidence_excerpt: str | None = None
    source_page: int | None = None
    source_chunk: int | None = None
    issues: list[str] = Field(default_factory=list)

    @field_validator("value", "evidence_excerpt")
    @classmethod
    def clean_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(str(value).strip().split())
        return cleaned or None


class LlmDocumentMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    company_name: LlmExtractionField = Field(default_factory=LlmExtractionField)
    reporting_period: LlmExtractionField = Field(default_factory=LlmExtractionField)
    document_type: LlmExtractionField = Field(default_factory=LlmExtractionField)
    currency: LlmExtractionField = Field(default_factory=LlmExtractionField)
    unit_scale: LlmExtractionField = Field(default_factory=LlmExtractionField)


class LlmMetricCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    value: str | None = None
    status: ExtractionFieldStatus = "found"
    currency: str | None = None
    unit: str | None = None
    evidence_excerpt: str | None = None
    source_page: int | None = None
    source_chunk: int | None = None
    issues: list[str] = Field(default_factory=list)

    @field_validator("value", mode="before")
    @classmethod
    def reject_float_value(cls, value):
        if isinstance(value, float):
            raise ValueError("LLM metric values must be strings, not binary floats.")
        return value

    @field_validator("name", "value", "currency", "unit", "evidence_excerpt")
    @classmethod
    def clean_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(str(value).strip().split())
        return cleaned or None


class LlmExtractionIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    field: str | None = None
    message: str
    evidence_excerpt: str | None = None
    source_page: int | None = None
    source_chunk: int | None = None


class LlmExtractionProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_chunks: list[int] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class LlmAssistedExtractionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_meta: LlmDocumentMeta = Field(default_factory=LlmDocumentMeta)
    metrics: list[LlmMetricCandidate] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    issues: list[LlmExtractionIssue] = Field(default_factory=list)
    provenance: LlmExtractionProvenance = Field(default_factory=LlmExtractionProvenance)
