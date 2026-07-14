from pydantic import BaseModel, Field, field_validator


class MemoryItem(BaseModel):
    memory_id: str
    content: str = Field(min_length=1)
    source: str = "chat"
    score: float | None = None

    @field_validator("content")
    @classmethod
    def content_cannot_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Memory content cannot be blank.")
        return value.strip()


class MemoryRecallResult(BaseModel):
    memories: list[MemoryItem]
    backend: str
    failed: bool = False
    error_message: str | None = None
