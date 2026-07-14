from pydantic import BaseModel


class DocumentSummary(BaseModel):
    document_id: str
    filename: str
    content_hash: str
    total_pages: int
    chunks_stored: int
    status: str
    error_message: str | None = None
    created_at: str
    updated_at: str


class DocumentListResponse(BaseModel):
    documents: list[DocumentSummary]


class UploadResponse(BaseModel):
    message: str
    document_id: str
    filename: str
    content_hash: str
    total_pages: int
    chunks_stored: int
    status: str
    duplicate: bool
    session_id: str
