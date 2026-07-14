from enum import Enum

from pydantic import BaseModel, ConfigDict


class DocumentEvidenceStatusType(str, Enum):
    REQUESTED_METRIC_NOT_FOUND = "requested_metric_not_found"
    METRIC_CLARIFICATION_NEEDED = "metric_clarification_needed"
    DOCUMENT_CLARIFICATION_NEEDED = "document_clarification_needed"


class DocumentEvidenceStatus(BaseModel):
    """Backend-controlled document evidence outcome for constrained natural answers."""

    model_config = ConfigDict(frozen=True)

    status: DocumentEvidenceStatusType
    requested_metric: str | None = None
    requested_year: str | None = None
    indexed_document_count: int
    searched_document_ids: tuple[str, ...]
    searched_scope: str
    explicit_document_scope: bool
    substitution_allowed: bool = False
    entity_reference: str | None = None


def format_document_evidence_status_for_prompt(status: DocumentEvidenceStatus) -> str:
    """Return minimal backend evidence facts without document text or internal data values."""
    if status.status == DocumentEvidenceStatusType.METRIC_CLARIFICATION_NEEDED:
        period = f" for {status.requested_year}" if status.requested_year else ""
        return (
            "The backend found an indexed uploaded document matching the referenced entity, "
            "but the user did not request a financial metric. Respond with exactly this one "
            f"sentence: \"Please specify which financial metric you want{period} in the "
            "matching indexed document.\" Do not add document facts. Do not ask them to "
            "upload another document."
        )
    if status.status == DocumentEvidenceStatusType.DOCUMENT_CLARIFICATION_NEEDED:
        return (
            "The backend found multiple indexed uploaded documents, but the user's financial "
            "analysis request does not identify one company or document. Ask which uploaded "
            "company or document they want analyzed. Do not select one arbitrarily and do not "
            "ask them to upload another document."
        )

    metric = status.requested_metric or "requested metric"
    period = f" for {status.requested_year}" if status.requested_year else ""
    scope = (
        "the selected uploaded document"
        if status.explicit_document_scope
        else "the indexed uploaded documents"
    )
    return (
        f"The backend searched {scope} and did not find a reported {metric}{period}. "
        "Respond naturally and concisely. Do not invent a value, calculate a value, or substitute "
        "a different financial metric. Do not ask the user to upload a document."
    )
