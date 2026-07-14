from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

from app.core.config import settings
from app.main import app
from app.schemas.auth import UserIdentity
from app.services.auth_service import AuthContext, require_normal_user
import app.api.routes.chat as chat_routes
import app.services.financial_analysis as financial_analysis


SHIELD_DOCUMENT_ID = "7cad6f3c-b262-5f3e-82ba-08aa0ce66f31"


@pytest.mark.parametrize(
    ("payload", "content", "expected_chunk_ids", "expected_status"),
    [
        (
            {
                "question": "What was Shield Plus revenue in 2024?",
                "use_user_documents": True,
            },
            "Revenue | 2024 | 25,258 | 2023 | 26,933",
            ["7101"],
            None,
        ),
        (
            {
                "question": "What was revenue in 2024?",
                "document_id": SHIELD_DOCUMENT_ID,
                "filename": "Shield-Plus.pdf",
            },
            "Revenue | 2024 | 25,258 | 2023 | 26,933",
            ["7101"],
            None,
        ),
        (
            {
                "question": "What was Shield-Plus revenue in 2024?",
                "use_user_documents": True,
            },
            "Revenue | 2024 | 25,258 | 2023 | 26,933",
            ["7101"],
            None,
        ),
        (
            {
                "question": (
                    "How did Shield Plus profit before tax change from 2023 to 2024?"
                ),
                "use_user_documents": True,
            },
            "Profit before tax | 2024 | (13,171) | 2023 | (11,514)",
            ["7101"],
            None,
        ),
        (
            {
                "question": (
                    "What does the Shield Plus other payables note in the uploaded report say?"
                ),
                "use_user_documents": True,
            },
            "Note 12 | Other payables and accruals | 2024 | 1,300",
            ["7101"],
            None,
        ),
        (
            {
                "question": "What was Shield Plus EBITDA in 2024?",
                "use_user_documents": True,
            },
            "Operating profit | 2024 | 5,000",
            [],
            "requested_metric_not_found",
        ),
    ],
)
def test_production_chat_orchestration_preserves_expected_final_evidence_ids(
    monkeypatch,
    payload,
    content,
    expected_chunk_ids,
    expected_status,
):
    owner_user_id = "production-parity-owner"
    documents = [
        {
            "document_id": SHIELD_DOCUMENT_ID,
            "filename": "Shield-Plus.pdf",
            "status": "indexed",
        },
        {
            "document_id": "other-document",
            "filename": "Other Company.pdf",
            "status": "indexed",
        },
    ]
    vector_record = {
        "id": 7101,
        "filename": "Shield-Plus.pdf",
        "document_id": SHIELD_DOCUMENT_ID,
        "owner_user_id": owner_user_id,
        "chunk_index": 36,
        "page_number": 8,
        "char_start": 100,
        "char_end": 220,
        "source_type": "table",
        "table_index": 4,
        "section_heading": "Financial statement",
        "content": content,
        "vector_distance": 0.1,
        "vector_score": 0.91,
        "vector_rank": 1,
    }
    keyword_record = {
        key: value
        for key, value in vector_record.items()
        if key not in {"vector_distance", "vector_score", "vector_rank"}
    }
    keyword_record.update({"keyword_score": 8.0, "keyword_rank": 1})
    events = []
    generated = {}

    monkeypatch.setattr(chat_routes, "list_documents", lambda _owner: documents)
    monkeypatch.setattr(chat_routes, "get_extraction", lambda *_args: None)
    monkeypatch.setattr(
        chat_routes,
        "embed_text",
        lambda _query: [0.01] * settings.EMBEDDING_DIMENSION,
    )
    monkeypatch.setattr(
        "app.db.vector_store.search_vector_chunk_records",
        lambda **kwargs: (
            [dict(vector_record)]
            if kwargs.get("document_id") == SHIELD_DOCUMENT_ID
            else []
        ),
    )
    monkeypatch.setattr(
        "app.db.vector_store.search_keyword_chunk_records",
        lambda **kwargs: (
            [dict(keyword_record)]
            if kwargs.get("document_id") == SHIELD_DOCUMENT_ID
            else []
        ),
    )
    monkeypatch.setattr(chat_routes, "_recall_memory_context", lambda *_args: [])
    monkeypatch.setattr(chat_routes, "_store_memory_candidate", lambda *_args: None)
    monkeypatch.setattr(
        chat_routes,
        "log_event",
        lambda _logger, event, *args, **fields: events.append((event, fields)),
    )

    def fake_stream(
        context_chunks,
        _question,
        _history,
        memory_context=None,
        context_status="strong",
        financial_metadata=None,
        document_evidence_status=None,
    ):
        _ = (memory_context, context_status, financial_metadata)
        generated["context_chunks"] = context_chunks
        generated["document_evidence_status"] = document_evidence_status
        yield "Controlled answer."

    monkeypatch.setattr(chat_routes, "stream_answer", fake_stream)
    app.dependency_overrides[require_normal_user] = lambda: _auth(owner_user_id)

    try:
        with TestClient(app) as client:
            response = client.post("/api/chat/stream", json=payload)
    finally:
        app.dependency_overrides.pop(require_normal_user, None)

    assert response.status_code == 200
    final_context = next(
        fields
        for event, fields in events
        if event == "chat.final_prompt_context"
    )
    assert final_context["chunk_ids"] == expected_chunk_ids
    assert final_context["context_count"] == len(expected_chunk_ids)
    if expected_chunk_ids:
        assert generated["context_chunks"]
        assert generated["document_evidence_status"] is None
    else:
        assert generated["context_chunks"] == []
        assert generated["document_evidence_status"].status.value == expected_status
        assert generated["document_evidence_status"].requested_metric == "EBITDA"


def test_multi_document_analysis_records_provenance_chunk_ids_in_final_context(
    monkeypatch,
):
    owner_user_id = "production-parity-analysis-owner"
    documents = [
        {"document_id": "doc-alpha", "filename": "Alpha.pdf", "status": "indexed"},
        {"document_id": "doc-beta", "filename": "Beta.pdf", "status": "indexed"},
    ]
    chunks = {
        "doc-alpha": [
            {
                "chunk_index": 4,
                "page_number": 7,
                "source_type": "table",
                "table_index": 1,
                "section_heading": "Statement of Comprehensive Income",
                "content": "Header: 2024 | 2023\nMetric: Revenue\nValues: 120 | 100",
            }
        ],
        "doc-beta": [
            {
                "chunk_index": 8,
                "page_number": 9,
                "source_type": "table",
                "table_index": 2,
                "section_heading": "Statement of Comprehensive Income",
                "content": "Header: 2024 | 2023\nMetric: Revenue\nValues: 90 | 80",
            }
        ],
    }
    events = []

    monkeypatch.setattr(chat_routes, "list_documents", lambda _owner: documents)
    monkeypatch.setattr(chat_routes, "get_extraction", lambda *_args: None)
    monkeypatch.setattr(
        chat_routes,
        "embed_text",
        lambda _query: (_ for _ in ()).throw(
            AssertionError("deterministic analysis must not call embeddings")
        ),
    )
    monkeypatch.setattr(
        financial_analysis,
        "get_chunk_records_by_document",
        lambda document_id, _owner: chunks[document_id],
    )
    monkeypatch.setattr(chat_routes, "_recall_memory_context", lambda *_args: [])
    monkeypatch.setattr(chat_routes, "_store_memory_candidate", lambda *_args: None)
    monkeypatch.setattr(
        chat_routes,
        "stream_answer",
        lambda *_args, **_kwargs: iter(["Controlled comparative analysis."]),
    )
    monkeypatch.setattr(
        chat_routes,
        "log_event",
        lambda _logger, event, *args, **fields: events.append((event, fields)),
    )
    app.dependency_overrides[require_normal_user] = lambda: _auth(owner_user_id)
    question = (
        "Which uploaded company shows the largest financial changes between 2023 and 2024? "
        "Compare the main increases and decreases using only supported figures from the documents."
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/chat/stream",
                json={"question": question, "use_user_documents": True},
            )
    finally:
        app.dependency_overrides.pop(require_normal_user, None)

    assert response.status_code == 200
    final_context = next(
        fields
        for event, fields in events
        if event == "chat.final_prompt_context"
    )
    assert set(final_context["chunk_ids"]) == {"doc-alpha:4", "doc-beta:8"}
    assert final_context["context_count"] > 0


def _auth(owner_user_id: str) -> AuthContext:
    return AuthContext(
        token="production-parity-token",
        user=UserIdentity(
            user_id=owner_user_id,
            email="production-parity@example.com",
            display_name="Production Parity",
            is_admin=False,
            account_type="user",
        ),
    )
