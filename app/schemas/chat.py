from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


TopK = Annotated[int, Field(ge=1, le=20)]


def _reject_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("Value cannot be blank.")
    return value


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    filename: str = ""
    document_id: str = ""
    use_user_documents: bool = False
    top_k: TopK = 5
    session_id: str = ""

    @field_validator("question")
    @classmethod
    def question_cannot_be_blank(cls, value: str) -> str:
        return _reject_blank(value)


class ExtractRequest(BaseModel):
    instruction: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    document_id: str = ""
    top_k: TopK = 5

    @field_validator("instruction", "filename")
    @classmethod
    def extract_fields_cannot_be_blank(cls, value: str) -> str:
        return _reject_blank(value)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    filename: str
    document_id: str = ""
    top_k: TopK = 5

    @field_validator("query")
    @classmethod
    def query_cannot_be_blank(cls, value: str) -> str:
        return _reject_blank(value)


class ClearHistoryRequest(BaseModel):
    session_id: str = Field(min_length=1)

    @field_validator("session_id")
    @classmethod
    def session_id_cannot_be_blank(cls, value: str) -> str:
        return _reject_blank(value)


class ChatSessionSummary(BaseModel):
    id: str
    title: str
    document_id: str = ""
    documentName: str = ""
    message_count: int
    status: Literal["idle", "generating", "interrupted"] = "idle"
    updated_at: float | None = None


class ChatSessionListResponse(BaseModel):
    sessions: list[ChatSessionSummary]


class SearchResultSource(BaseModel):
    document_id: str | None = None
    filename: str
    chunk_index: int
    page_number: int | None = None
    char_start: int | None = None
    char_end: int | None = None


class SearchResultScores(BaseModel):
    hybrid_score: float
    vector_score: float | None = None
    keyword_score: float | None = None
    vector_rank: int | None = None
    keyword_rank: int | None = None


class SearchResult(BaseModel):
    content: str
    source: SearchResultSource
    scores: SearchResultScores


class SearchResponse(BaseModel):
    query: str
    filename: str
    top_k: int = Field(ge=1, le=20)
    retrieval: Literal["hybrid_rrf_bm25_vector"]
    results: list[SearchResult]
    message: str | None = None
