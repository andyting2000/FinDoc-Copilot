from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

from app.core.config import settings
from app.db.connection import close_pool
from app.schemas.chat import ChatRequest
from app.services.pdf_parser import chunk_text, chunk_text_with_metadata, strip_nul_characters


def test_backend_health_degrades_without_database(monkeypatch):
    close_pool()
    monkeypatch.setattr(
        settings,
        "POSTGRES_URL",
        "postgresql://postgres:password@127.0.0.1:1/findoc_db",
    )

    from app.main import app

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"]["ready"] is False
    assert body["database"]["error"]
    close_pool()


def test_chunk_text_creates_overlapping_chunks():
    text = " ".join(f"word{i}" for i in range(80))

    chunks = chunk_text(text, chunk_size=120, overlap=30)

    assert len(chunks) > 1
    assert all(chunk.strip() for chunk in chunks)
    assert chunks[0] != chunks[1]


def test_chunk_text_with_metadata_is_deterministic_and_located():
    text = (
        "\n--- Page 1 ---\n"
        + " ".join(f"alpha{i}" for i in range(20))
        + "\n--- Page 2 ---\n"
        + " ".join(f"beta{i}" for i in range(20))
    )

    first = chunk_text_with_metadata(text, chunk_size=90, overlap=20)
    second = chunk_text_with_metadata(text, chunk_size=90, overlap=20)

    assert first == second
    assert chunk_text(text, chunk_size=90, overlap=20) == [
        chunk["content"] for chunk in first
    ]
    assert [chunk["chunk_index"] for chunk in first] == list(range(len(first)))
    assert {chunk["page_number"] for chunk in first} <= {1, 2}
    assert any(chunk["page_number"] == 2 for chunk in first)
    assert all(chunk["char_start"] < chunk["char_end"] for chunk in first)
    assert all(
        text[chunk["char_start"]:chunk["char_end"]] == chunk["content"]
        for chunk in first
    )


def test_pdf_text_sanitizer_removes_nul_characters():
    text = "Revenue\x00 was $10 million.\x00"

    assert strip_nul_characters(text) == "Revenue was $10 million."
    assert all("\x00" not in chunk for chunk in chunk_text(text, chunk_size=20, overlap=5))


def test_chat_request_requires_question():
    request = ChatRequest(question="What are total assets?", filename="report.pdf")

    assert request.top_k == 5
    with pytest.raises(ValidationError):
        ChatRequest(filename="report.pdf")
