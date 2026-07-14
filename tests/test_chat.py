from fastapi.testclient import TestClient
import json
import logging
import redis
from types import SimpleNamespace
import uuid

from app.main import app
from app.core.config import settings
from app.db.document_store import delete_document, mark_document_processing, queue_document
from app.schemas.memory import MemoryItem, MemoryRecallResult
from app.schemas.auth import UserIdentity
from app.services.auth_service import (
    AuthContext,
    register_user,
    require_normal_user,
    user_id_for_email,
)
import app.services.session_service as session_service
import app.api.routes.chat as chat_routes
from app.services.document_evidence_status import DocumentEvidenceStatusType


SINGLE_ANALYSIS_PROMPT = (
    "Which financial figures changed the most between 2023 and 2024? "
    "Show the largest increases and decreases and explain what the document supports."
)
MULTI_ANALYSIS_PROMPT = (
    "Which uploaded company shows the largest financial changes between 2023 and 2024? "
    "Compare the main increases and decreases using only supported figures from the documents."
)


class FailingRedis:
    def get(self, *_args, **_kwargs):
        raise redis.RedisError("redis unavailable")

    def set(self, *_args, **_kwargs):
        raise redis.RedisError("redis unavailable")

    def delete(self, *_args, **_kwargs):
        raise redis.RedisError("redis unavailable")

    def scan_iter(self, *_args, **_kwargs):
        raise redis.RedisError("redis unavailable")


def test_chat_stream_allows_no_pdf_conversation(monkeypatch):
    monkeypatch.setattr("app.core.config.settings.AUTH_USERNAME", "chat-user")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD", "chat-password")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD_HASH", "")
    monkeypatch.setattr(
        "app.api.routes.chat.embed_text",
        lambda _query: (_ for _ in ()).throw(AssertionError("embedding should not run")),
    )

    def fake_stream_answer(context_chunks, question, history):
        assert context_chunks == []
        assert question == "Hello"
        assert history == []
        yield "Hello from FinDoc."

    monkeypatch.setattr("app.api.routes.chat.stream_answer", fake_stream_answer)

    session_id = f"no-pdf-chat-{uuid.uuid4().hex}"

    with TestClient(app) as client:
        login_response = client.post(
            "/api/auth/login",
            json=login_payload("chat-user", "chat-password"),
        )
        token = login_response.json()["access_token"]
        response = client.post(
            "/api/chat/stream",
            headers={"Authorization": f"Bearer {token}"},
            json={"question": "Hello", "session_id": session_id},
        )

    assert response.status_code == 200
    assert '"type": "token"' in response.text
    assert '"content": "Hello from FinDoc."' in response.text
    assert "data: [DONE]" in response.text


def test_chat_stream_allows_general_finance_question_without_forcing_user_documents(monkeypatch):
    monkeypatch.setattr("app.core.config.settings.AUTH_USERNAME", "general-user")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD", "general-password")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD_HASH", "")
    monkeypatch.setattr(
        "app.api.routes.chat.embed_text",
        lambda _query: (_ for _ in ()).throw(AssertionError("embedding should not run")),
    )

    def fake_stream_answer(context_chunks, question, history):
        assert context_chunks == []
        assert question == "What is EBITDA?"
        assert history == []
        yield "EBITDA is earnings before interest, taxes, depreciation, and amortization."

    monkeypatch.setattr("app.api.routes.chat.stream_answer", fake_stream_answer)

    with TestClient(app) as client:
        login_response = client.post(
            "/api/auth/login",
            json=login_payload("general-user", "general-password"),
        )
        token = login_response.json()["access_token"]
        response = client.post(
            "/api/chat/stream",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "question": "What is EBITDA?",
                "use_user_documents": True,
                "session_id": f"general-{uuid.uuid4().hex}",
            },
        )

    assert response.status_code == 200
    assert "earnings before interest" in response.text
    assert "I don't have enough evidence" not in response.text


def test_chat_uses_indexed_context_while_other_pdfs_are_queued_and_processing(monkeypatch):
    username = f"chat-indexing-{uuid.uuid4().hex}"
    password = "chat-password"
    queued_document_id = str(uuid.uuid4())
    processing_document_id = str(uuid.uuid4())
    monkeypatch.setattr(
        "app.api.routes.chat.embed_text",
        lambda _query: [0.01] * settings.EMBEDDING_DIMENSION,
    )
    monkeypatch.setattr(
        "app.api.routes.chat.search_hybrid_chunk_records",
        lambda **kwargs: [
            {
                "id": 1,
                "filename": "indexed-report.pdf",
                "document_id": "indexed-document",
                "owner_user_id": kwargs["owner_user_id"],
                "chunk_index": 0,
                "page_number": 1,
                "char_start": 0,
                "char_end": 28,
                "content": "Total assets were RM 100,000.",
                "hybrid_score": 0.01,
                "vector_score": 0.22,
            }
        ],
    )
    monkeypatch.setattr("app.api.routes.chat.get_extraction", lambda *_args, **_kwargs: None)

    def fake_stream_answer(context_chunks, question, _history, **_kwargs):
        assert question == "What are the total assets?"
        assert "Total assets were RM 100,000." in context_chunks[0]
        yield "The indexed report states total assets of RM 100,000."

    monkeypatch.setattr("app.api.routes.chat.stream_answer", fake_stream_answer)

    with TestClient(app) as client:
        register_user(email_for(username), password)
        login_response = client.post(
            "/api/auth/login",
            json=login_payload(username, password),
        )
        token = login_response.json()["access_token"]
        owner_user_id = login_response.json()["user"]["user_id"]
        queue_document(
            queued_document_id,
            owner_user_id,
            "queued.pdf",
            f"queued-{uuid.uuid4().hex}",
            0,
        )
        queue_document(
            processing_document_id,
            owner_user_id,
            "processing.pdf",
            f"processing-{uuid.uuid4().hex}",
            0,
        )
        mark_document_processing(processing_document_id, owner_user_id)

        try:
            response = client.post(
                "/api/chat/stream",
                headers={"Authorization": f"Bearer {token}"},
                json={
                    "question": "What are the total assets?",
                    "use_user_documents": True,
                    "session_id": f"chat-indexing-{uuid.uuid4().hex}",
                },
            )
        finally:
            delete_document(queued_document_id, owner_user_id)
            delete_document(processing_document_id, owner_user_id)

    assert response.status_code == 200
    assert "RM 100,000" in response.text
    assert "data: [DONE]" in response.text


def test_chat_stream_uses_user_documents_for_broad_company_finance_question(monkeypatch):
    monkeypatch.setattr("app.core.config.settings.AUTH_USERNAME", "broad-doc-user")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD", "broad-doc-password")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD_HASH", "")
    monkeypatch.setattr(
        "app.api.routes.chat.embed_text",
        lambda _query: [0.01] * settings.EMBEDDING_DIMENSION,
    )
    search_calls = []

    def fake_search_hybrid_chunk_records(**kwargs):
        search_calls.append(kwargs)
        return [
            {
                "id": 1,
                "filename": "report.pdf",
                "document_id": "doc-1",
                "owner_user_id": kwargs["owner_user_id"],
                "chunk_index": 0,
                "page_number": 1,
                "char_start": 0,
                "char_end": 90,
                "content": (
                    "The statement of comprehensive income shows 2024 turnover of RM 100,000 "
                    "and profit before taxation of RM 10,000."
                ),
                "hybrid_score": 0.04,
                "vector_score": 0.9,
                "keyword_rank": 1,
                "keyword_score": 1.2,
            }
        ]

    def fake_stream_answer(
        context_chunks,
        question,
        _history,
        memory_context=None,
        context_status="strong",
    ):
        assert question == "How did the company perform financially in 2024?"
        assert memory_context == []
        assert context_status == "strong"
        assert "statement of comprehensive income" in context_chunks[0]
        yield "Based on the retrieved context, the company reported turnover and profit before taxation."

    monkeypatch.setattr(
        "app.api.routes.chat.search_hybrid_chunk_records",
        fake_search_hybrid_chunk_records,
    )
    monkeypatch.setattr("app.api.routes.chat.get_extraction", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("app.api.routes.chat.stream_answer", fake_stream_answer)

    with TestClient(app) as client:
        login_response = client.post(
            "/api/auth/login",
            json=login_payload("broad-doc-user", "broad-doc-password"),
        )
        token = login_response.json()["access_token"]
        response = client.post(
            "/api/chat/stream",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "question": "How did the company perform financially in 2024?",
                "use_user_documents": True,
                "session_id": f"broad-doc-{uuid.uuid4().hex}",
            },
        )

    assert response.status_code == 200
    assert "turnover and profit before taxation" in response.text
    assert len(search_calls) == 1
    assert search_calls[0]["filename"] == ""
    assert search_calls[0]["document_id"] is None
    assert search_calls[0]["owner_user_id"] == user_id_for_email(email_for("broad-doc-user"))


def test_chat_stream_uses_recalled_user_memory(monkeypatch):
    monkeypatch.setattr("app.core.config.settings.AUTH_USERNAME", "memory-user")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD", "memory-password")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD_HASH", "")
    monkeypatch.setattr(
        "app.api.routes.chat.recall_memories",
        lambda _user_id, _query: MemoryRecallResult(
            memories=[
                MemoryItem(
                    memory_id="mem-1",
                    content="The user prefers answers in SGD.",
                )
            ],
            backend="local",
        ),
    )

    def fake_stream_answer(_context, question, _history, memory_context=None):
        assert question == "How should you format currency?"
        assert memory_context == ["The user prefers answers in SGD."]
        yield "I will use SGD when currency formatting is needed."

    monkeypatch.setattr("app.api.routes.chat.stream_answer", fake_stream_answer)

    with TestClient(app) as client:
        login_response = client.post(
            "/api/auth/login",
            json=login_payload("memory-user", "memory-password"),
        )
        token = login_response.json()["access_token"]
        response = client.post(
            "/api/chat/stream",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "question": "How should you format currency?",
                "session_id": f"memory-{uuid.uuid4().hex}",
            },
        )

    assert response.status_code == 200
    assert "SGD when currency formatting" in response.text


def test_chat_stream_continues_when_memory_lookup_fails(monkeypatch):
    monkeypatch.setattr("app.core.config.settings.AUTH_USERNAME", "memory-fail-user")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD", "memory-fail-password")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD_HASH", "")
    monkeypatch.setattr(
        "app.api.routes.chat.recall_memories",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("memory unavailable")
        ),
    )

    def fake_stream_answer(context_chunks, question, history):
        assert context_chunks == []
        assert question == "Hello without memory"
        assert history == []
        yield "Still answering."

    monkeypatch.setattr("app.api.routes.chat.stream_answer", fake_stream_answer)

    with TestClient(app) as client:
        login_response = client.post(
            "/api/auth/login",
            json=login_payload("memory-fail-user", "memory-fail-password"),
        )
        token = login_response.json()["access_token"]
        response = client.post(
            "/api/chat/stream",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "question": "Hello without memory",
                "session_id": f"memory-fail-{uuid.uuid4().hex}",
            },
        )

    assert response.status_code == 200
    assert '"content": "Still answering."' in response.text


def test_chat_stream_stores_explicit_memory_after_completion(monkeypatch):
    monkeypatch.setattr("app.core.config.settings.AUTH_USERNAME", "memory-write-user")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD", "memory-write-password")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD_HASH", "")
    stored = []
    monkeypatch.setattr("app.api.routes.chat.recall_memories", lambda *_args: MemoryRecallResult(memories=[], backend="local"))
    monkeypatch.setattr(
        "app.api.routes.chat.add_memory",
        lambda user_id, content: stored.append((user_id, content)),
    )
    monkeypatch.setattr(
        "app.api.routes.chat.stream_answer",
        lambda _context, _question, _history: iter(["Got it."]),
    )

    with TestClient(app) as client:
        login_response = client.post(
            "/api/auth/login",
            json=login_payload("memory-write-user", "memory-write-password"),
        )
        token = login_response.json()["access_token"]
        user_id = login_response.json()["user"]["user_id"]
        response = client.post(
            "/api/chat/stream",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "question": "Remember that my company reports in SGD.",
                "session_id": f"memory-write-{uuid.uuid4().hex}",
            },
        )

    assert response.status_code == 200
    assert stored == [(user_id, "my company reports in SGD.")]


def test_chat_stream_encodes_markdown_newlines_as_json_tokens(monkeypatch):
    monkeypatch.setattr("app.core.config.settings.AUTH_USERNAME", "markdown-user")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD", "markdown-password")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD_HASH", "")

    def fake_stream_answer(_context_chunks, _question, _history):
        yield "# Revenue\n"
        yield "- Total: $10 million\n"

    monkeypatch.setattr("app.api.routes.chat.stream_answer", fake_stream_answer)

    session_id = f"markdown-chat-{uuid.uuid4().hex}"

    with TestClient(app) as client:
        login_response = client.post(
            "/api/auth/login",
            json=login_payload("markdown-user", "markdown-password"),
        )
        token = login_response.json()["access_token"]
        response = client.post(
            "/api/chat/stream",
            headers={"Authorization": f"Bearer {token}"},
            json={"question": "Format this", "session_id": session_id},
        )
        history_response = client.get(
            f"/api/chat/history/{session_id}",
            headers={"Authorization": f"Bearer {token}"},
        )

    assert response.status_code == 200
    assert '"content": "# Revenue\\n"' in response.text
    assert '"content": "- Total: $10 million\\n"' in response.text
    assert history_response.json()["messages"][-1]["content"] == (
        "# Revenue\n- Total: $10 million\n"
    )


def test_chat_history_route_restores_completed_stream(monkeypatch):
    monkeypatch.setattr("app.core.config.settings.AUTH_USERNAME", "history-user")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD", "history-password")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD_HASH", "")
    monkeypatch.setattr(
        "app.api.routes.chat.stream_answer",
        lambda _context, _question, _history: iter(["Restored answer."]),
    )

    session_id = f"history-{uuid.uuid4().hex}"

    with TestClient(app) as client:
        login_response = client.post(
            "/api/auth/login",
            json=login_payload("history-user", "history-password"),
        )
        token = login_response.json()["access_token"]
        stream_response = client.post(
            "/api/chat/stream",
            headers={"Authorization": f"Bearer {token}"},
            json={"question": "Remember this", "session_id": session_id},
        )
        history_response = client.get(
            f"/api/chat/history/{session_id}",
            headers={"Authorization": f"Bearer {token}"},
        )

    assert stream_response.status_code == 200
    assert history_response.status_code == 200
    assert history_response.json()["messages"] == [
        {"role": "user", "content": "Remember this"},
        {"role": "assistant", "content": "Restored answer."},
    ]


def test_chat_stream_persists_user_message_before_generation_finishes(monkeypatch):
    monkeypatch.setattr("app.core.config.settings.AUTH_USERNAME", "pending-chat-user")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD", "pending-chat-password")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD_HASH", "")
    monkeypatch.setattr(session_service, "_redis", FailingRedis())
    session_service._memory_histories.clear()
    session_service._memory_sessions.clear()

    session_id = f"pending-chat-{uuid.uuid4().hex}"
    observed = {}

    def fake_stream_answer(_context, question, history):
        assert question == "Persist me first"
        assert history == []
        user_id = user_id_for_email(email_for("pending-chat-user"))
        observed["history_during_generation"] = session_service.get_history(session_id, user_id)
        observed["sessions_during_generation"] = session_service.list_sessions(user_id)
        yield "Completed later."

    monkeypatch.setattr("app.api.routes.chat.stream_answer", fake_stream_answer)

    with TestClient(app) as client:
        login_response = client.post(
            "/api/auth/login",
            json=login_payload("pending-chat-user", "pending-chat-password"),
        )
        token = login_response.json()["access_token"]
        response = client.post(
            "/api/chat/stream",
            headers={"Authorization": f"Bearer {token}"},
            json={"question": "Persist me first", "session_id": session_id},
        )
        history_response = client.get(
            f"/api/chat/history/{session_id}",
            headers={"Authorization": f"Bearer {token}"},
        )

    assert response.status_code == 200
    assert observed["history_during_generation"] == [
        {"role": "user", "content": "Persist me first"},
    ]
    pending_session = observed["sessions_during_generation"][0]
    assert pending_session["id"] == session_id
    assert pending_session["status"] == "generating"
    assert history_response.json()["messages"] == [
        {"role": "user", "content": "Persist me first"},
        {"role": "assistant", "content": "Completed later."},
    ]


def test_chat_stream_returns_sse_error_when_retrieval_fails(monkeypatch):
    monkeypatch.setattr("app.core.config.settings.AUTH_USERNAME", "error-user")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD", "error-password")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD_HASH", "")

    def fail_retrieval(*_args, **_kwargs):
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr("app.api.routes.chat.retrieve_context", fail_retrieval)

    session_id = f"retrieval-error-{uuid.uuid4().hex}"

    with TestClient(app) as client:
        login_response = client.post(
            "/api/auth/login",
            json=login_payload("error-user", "error-password"),
        )
        token = login_response.json()["access_token"]
        response = client.post(
            "/api/chat/stream",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "question": "What is revenue?",
                "filename": "report.pdf",
                "session_id": session_id,
            },
        )

    assert response.status_code == 200
    assert '"type": "error"' in response.text
    assert '"message": "provider unavailable"' in response.text
    assert '"partial": false' in response.text


def test_chat_stream_reports_partial_generation_failure(monkeypatch):
    monkeypatch.setattr("app.core.config.settings.AUTH_USERNAME", "partial-error-user")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD", "partial-error-password")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD_HASH", "")

    def fail_after_token(_context_chunks, _question, _history):
        yield "Partial answer."
        raise RuntimeError("provider interrupted")

    monkeypatch.setattr("app.api.routes.chat.stream_answer", fail_after_token)

    with TestClient(app) as client:
        login_response = client.post(
            "/api/auth/login",
            json=login_payload("partial-error-user", "partial-error-password"),
        )
        token = login_response.json()["access_token"]
        response = client.post(
            "/api/chat/stream",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "question": "Explain revenue",
                "session_id": f"partial-error-{uuid.uuid4().hex}",
            },
        )

    assert response.status_code == 200
    assert '"type": "status"' in response.text
    assert '"content": "Partial answer."' in response.text
    assert '"type": "error"' in response.text
    assert '"message": "provider interrupted"' in response.text
    assert '"partial": true' in response.text


def test_chat_stream_can_use_user_global_pdf_context(monkeypatch):
    monkeypatch.setattr("app.core.config.settings.AUTH_USERNAME", "global-pdf-user")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD", "global-pdf-password")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD_HASH", "")
    monkeypatch.setattr(
        "app.api.routes.chat.embed_text",
        lambda _query: [0.01] * settings.EMBEDDING_DIMENSION,
    )

    search_calls = []

    def fake_search_hybrid_chunk_records(
        query,
        query_embedding,
        filename,
        top_k,
        owner_user_id,
        document_id=None,
    ):
        search_calls.append(
            {
                "query": query,
                "query_embedding": query_embedding,
                "filename": filename,
                "top_k": top_k,
                "owner_user_id": owner_user_id,
                "document_id": document_id,
            }
        )
        return [
            {
                "id": 1,
                "filename": "report.pdf",
                "document_id": "doc-1",
                "owner_user_id": owner_user_id,
                "chunk_index": 0,
                "page_number": 1,
                "char_start": 0,
                "char_end": 25,
                "content": "Revenue for 2024 was $10 million.",
                "hybrid_score": 0.04,
                "vector_score": 0.9,
                "keyword_rank": 1,
                "keyword_score": 1.2,
            }
        ]

    def fake_stream_answer(context_chunks, question, history):
        assert context_chunks == [
            "[Source: document_id=doc-1, filename=report.pdf, page=1, chunk=0, chars=0-25]\n"
            "Revenue for 2024 was $10 million."
        ]
        assert question == "What is revenue?"
        assert history == []
        yield "Revenue for 2024 was $10 million."

    monkeypatch.setattr(
        "app.api.routes.chat.search_hybrid_chunk_records",
        fake_search_hybrid_chunk_records,
    )
    monkeypatch.setattr("app.api.routes.chat.stream_answer", fake_stream_answer)

    session_id = f"global-pdf-{uuid.uuid4().hex}"

    with TestClient(app) as client:
        login_response = client.post(
            "/api/auth/login",
            json=login_payload("global-pdf-user", "global-pdf-password"),
        )
        token = login_response.json()["access_token"]
        response = client.post(
            "/api/chat/stream",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "question": "What is revenue?",
                "use_user_documents": True,
                "session_id": session_id,
            },
        )

    assert response.status_code == 200
    assert '"content": "Revenue for 2024 was $10 million."' in response.text
    assert search_calls == [
        {
            "query": "What is revenue?",
            "query_embedding": [0.01] * settings.EMBEDDING_DIMENSION,
            "filename": "",
            "top_k": 5,
            "owner_user_id": user_id_for_email(email_for("global-pdf-user")),
            "document_id": None,
        }
    ]


def test_chat_corrective_v84_generates_from_validated_document_context(monkeypatch):
    monkeypatch.setattr("app.core.config.settings.AUTH_USERNAME", "simple-chat-user")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD", "simple-chat-password")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD_HASH", "")
    embed_calls = []
    search_calls = []

    def fake_embed(query):
        embed_calls.append(query)
        return [0.01] * settings.EMBEDDING_DIMENSION

    def fake_search_hybrid_chunk_records(**kwargs):
        search_calls.append(kwargs)
        return [
            {
                "id": 1,
                "filename": "report.pdf",
                "document_id": kwargs["document_id"],
                "owner_user_id": kwargs["owner_user_id"],
                "chunk_index": 0,
                "page_number": 1,
                "char_start": 0,
                "char_end": 38,
                "content": "Total assets were RM 42,000.",
                "hybrid_score": 0.04,
                "vector_score": 0.9,
                "keyword_rank": 1,
                "keyword_score": 1.2,
            }
        ]

    def fake_stream_answer(
        context_chunks,
        question,
        _history,
        memory_context=None,
        context_status="strong",
        financial_metadata=None,
    ):
        assert question == "What are the total assets?"
        assert memory_context == []
        assert context_status == "strong"
        assert financial_metadata == {"currency": None, "unit_scale": None}
        assert "Total assets were RM 42,000" in context_chunks[0]
        yield "Total assets were RM 42,000."

    monkeypatch.setattr("app.api.routes.chat.embed_text", fake_embed)
    monkeypatch.setattr(
        "app.api.routes.chat.search_hybrid_chunk_records",
        fake_search_hybrid_chunk_records,
    )
    monkeypatch.setattr("app.api.routes.chat.get_extraction", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("app.api.routes.chat.stream_answer", fake_stream_answer)

    with TestClient(app) as client:
        login_response = client.post(
            "/api/auth/login",
            json=login_payload("simple-chat-user", "simple-chat-password"),
        )
        token = login_response.json()["access_token"]
        user_id = login_response.json()["user"]["user_id"]
        response = client.post(
            "/api/chat/stream",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "question": "What are the total assets?",
                "filename": "report.pdf",
                "document_id": "doc-simple",
                "session_id": f"simple-chat-{uuid.uuid4().hex}",
            },
        )

    assert response.status_code == 200
    assert "Total assets were RM 42,000." in response.text
    assert embed_calls == ["What are the total assets?"]
    assert len(search_calls) == 1
    assert search_calls[0]["query"] == "What are the total assets?"
    assert search_calls[0]["owner_user_id"] == user_id
    assert search_calls[0]["document_id"] == "doc-simple"


def test_chat_corrective_v84_uses_hybrid_retrieval_once_when_initial_evidence_is_strong(monkeypatch):
    monkeypatch.setattr("app.core.config.settings.AUTH_USERNAME", "baseline-chat-user")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD", "baseline-chat-password")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD_HASH", "")
    embed_calls = []
    search_calls = []

    def fake_embed(query):
        embed_calls.append(query)
        return [0.01] * settings.EMBEDDING_DIMENSION

    def fake_search_hybrid_chunk_records(**kwargs):
        search_calls.append(kwargs)
        return [
            {
                "id": 1,
                "filename": "report.pdf",
                "document_id": "doc-1",
                "owner_user_id": kwargs["owner_user_id"],
                "chunk_index": 0,
                "page_number": 1,
                "char_start": 0,
                "char_end": 25,
                "content": "Revenue for 2024 was $10 million.",
                "hybrid_score": 0.04,
                "vector_score": 0.9,
                "keyword_rank": 1,
                "keyword_score": 1.2,
            }
        ]

    def fake_stream_answer(context_chunks, question, _history):
        assert question == "What were sales in 2024?"
        assert "Revenue for 2024 was $10 million" in context_chunks[0]
        yield "Revenue for 2024 was $10 million."

    monkeypatch.setattr("app.api.routes.chat.embed_text", fake_embed)
    monkeypatch.setattr(
        "app.api.routes.chat.search_hybrid_chunk_records",
        fake_search_hybrid_chunk_records,
    )
    monkeypatch.setattr("app.api.routes.chat.stream_answer", fake_stream_answer)

    with TestClient(app) as client:
        login_response = client.post(
            "/api/auth/login",
            json=login_payload("baseline-chat-user", "baseline-chat-password"),
        )
        token = login_response.json()["access_token"]
        response = client.post(
            "/api/chat/stream",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "question": "What were sales in 2024?",
                "filename": "report.pdf",
                "session_id": f"baseline-chat-{uuid.uuid4().hex}",
            },
        )

    assert response.status_code == 200
    assert "Revenue for 2024 was $10 million" in response.text
    assert embed_calls == ["What were sales in 2024?"]
    assert len(search_calls) == 1
    assert search_calls[0]["query"] == "What were sales in 2024?"


def test_chat_corrective_v84_allows_usable_partial_generation(monkeypatch):
    monkeypatch.setattr("app.core.config.settings.AUTH_USERNAME", "stable-partial-user")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD", "stable-partial-password")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD_HASH", "")
    monkeypatch.setattr(
        "app.api.routes.chat.embed_text",
        lambda _query: [0.01] * settings.EMBEDDING_DIMENSION,
    )
    monkeypatch.setattr(
        "app.api.routes.chat.search_hybrid_chunk_records",
        lambda **_kwargs: [
            {
                "id": 1,
                "filename": "report.pdf",
                "document_id": "doc-1",
                "owner_user_id": "user-1",
                "chunk_index": 2,
                "page_number": 3,
                "char_start": 40,
                "char_end": 92,
                "content": "Liquid funds at year-end 2024 were 1,000.",
                "hybrid_score": 0.0,
                "vector_score": 0.62,
            }
        ],
    )

    def fake_stream_answer(
        context_chunks,
        question,
        _history,
        memory_context=None,
        context_status="strong",
    ):
        assert question == "How much cash did the company have in 2024?"
        assert memory_context == []
        assert context_status == "partial"
        assert "Liquid funds" in context_chunks[0]
        yield "The retrieved context discusses cash and bank balances, but the exact value is not clearly available."

    monkeypatch.setattr("app.api.routes.chat.stream_answer", fake_stream_answer)

    with TestClient(app) as client:
        login_response = client.post(
            "/api/auth/login",
            json=login_payload("stable-partial-user", "stable-partial-password"),
        )
        token = login_response.json()["access_token"]
        response = client.post(
            "/api/chat/stream",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "question": "How much cash did the company have in 2024?",
                "filename": "report.pdf",
                "session_id": f"stable-partial-{uuid.uuid4().hex}",
            },
        )

    assert response.status_code == 200
    assert "exact value is not clearly available" in response.text
    assert "I don't have enough evidence" not in response.text


def test_chat_corrective_embedding_failure_preserves_initial_usable_partial_evidence(monkeypatch):
    monkeypatch.setattr("app.core.config.settings.AUTH_USERNAME", "corrective-fail-user")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD", "corrective-fail-password")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD_HASH", "")
    embed_calls = []

    def fake_embed(query):
        embed_calls.append(query)
        if len(embed_calls) == 1:
            return [0.01] * settings.EMBEDDING_DIMENSION
        raise RuntimeError("corrective embedding unavailable")

    monkeypatch.setattr("app.api.routes.chat.embed_text", fake_embed)
    monkeypatch.setattr(
        "app.api.routes.chat.search_hybrid_chunk_records",
        lambda **_kwargs: [
            {
                "id": 1,
                "filename": "report.pdf",
                "document_id": "doc-1",
                "owner_user_id": "user-1",
                "chunk_index": 2,
                "page_number": 3,
                "char_start": 40,
                "char_end": 92,
                "content": "Profit before taxation for 2024 was $5 million.",
                "hybrid_score": 0.02,
                "vector_score": 0.3,
                "keyword_rank": 1,
                "keyword_score": 1.2,
            }
        ],
    )

    def fake_stream_answer(
        context_chunks,
        question,
        _history,
        memory_context=None,
        context_status="strong",
    ):
        assert question == "How did profit before tax change from 2023 to 2024?"
        assert memory_context == []
        assert context_status == "partial"
        assert "Profit before taxation for 2024 was $5 million" in context_chunks[0]
        yield "Using the available context, profit before taxation for 2024 was $5 million."

    monkeypatch.setattr("app.api.routes.chat.stream_answer", fake_stream_answer)

    with TestClient(app) as client:
        login_response = client.post(
            "/api/auth/login",
            json=login_payload("corrective-fail-user", "corrective-fail-password"),
        )
        token = login_response.json()["access_token"]
        response = client.post(
            "/api/chat/stream",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "question": "How did profit before tax change from 2023 to 2024?",
                "filename": "report.pdf",
                "session_id": f"corrective-fail-{uuid.uuid4().hex}",
            },
        )

    assert response.status_code == 200
    assert "available context" in response.text
    assert "I don't have enough evidence" not in response.text
    assert len(embed_calls) == 2


def test_chat_stream_uses_fallback_for_weak_retrieval(monkeypatch):
    monkeypatch.setattr("app.core.config.settings.AUTH_USERNAME", "weak-retrieval-user")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD", "weak-retrieval-password")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD_HASH", "")
    monkeypatch.setattr(
        "app.api.routes.chat.embed_text",
        lambda _query: [0.01] * settings.EMBEDDING_DIMENSION,
    )

    monkeypatch.setattr(
        "app.api.routes.chat.search_hybrid_chunk_records",
        lambda **_kwargs: [
            {
                "id": 1,
                "filename": "report.pdf",
                "document_id": "doc-1",
                "owner_user_id": "user-1",
                "chunk_index": 0,
                "page_number": 1,
                "char_start": 0,
                "char_end": 50,
                "content": "The lease footnote discusses office space.",
                "hybrid_score": 0.01,
                "vector_score": 0.1,
            }
        ],
    )
    monkeypatch.setattr(
        "app.api.routes.chat.stream_answer",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("answer generation should not run for weak retrieval")
        ),
    )

    session_id = f"weak-retrieval-{uuid.uuid4().hex}"

    with TestClient(app) as client:
        login_response = client.post(
            "/api/auth/login",
            json=login_payload("weak-retrieval-user", "weak-retrieval-password"),
        )
        token = login_response.json()["access_token"]
        response = client.post(
            "/api/chat/stream",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "question": "What was revenue?",
                "filename": "report.pdf",
                "session_id": session_id,
            },
        )
        history_response = client.get(
            f"/api/chat/history/{session_id}",
            headers={"Authorization": f"Bearer {token}"},
        )

    assert response.status_code == 200
    assert "I don't have enough evidence" in response.text
    assert "data: [DONE]" in response.text
    assert history_response.json()["messages"][-1]["content"].startswith(
        "I don't have enough evidence"
    )


def test_chat_stream_generates_natural_unsupported_metric_answer_from_indexed_documents(monkeypatch):
    monkeypatch.setattr("app.core.config.settings.AUTH_USERNAME", "partial-doc-user")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD", "partial-doc-password")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD_HASH", "")
    monkeypatch.setattr(
        "app.api.routes.chat.list_documents",
        lambda _owner_user_id: [
            {"document_id": "doc-1", "filename": "report.pdf", "status": "indexed"}
        ],
    )
    monkeypatch.setattr(
        "app.api.routes.chat.embed_text",
        lambda _query: [0.01] * settings.EMBEDDING_DIMENSION,
    )
    monkeypatch.setattr(
        "app.api.routes.chat.search_hybrid_chunk_records",
        lambda **_kwargs: [
            {
                "id": 1,
                "filename": "report.pdf",
                "document_id": "doc-1",
                "owner_user_id": "user-1",
                "chunk_index": 2,
                "page_number": 3,
                "char_start": 40,
                "char_end": 92,
                "content": "Adjusted operating profit was $5 million.",
                "hybrid_score": 0.012,
                "vector_score": 0.24,
            }
        ],
    )

    generated = {}

    def fake_stream_answer(
        context_chunks,
        question,
        _history,
        memory_context=None,
        context_status="strong",
        financial_metadata=None,
        document_evidence_status=None,
    ):
        generated["context_chunks"] = context_chunks
        generated["question"] = question
        generated["status"] = document_evidence_status
        yield "The requested measure is not reported in the indexed document context for 2024."

    monkeypatch.setattr("app.api.routes.chat.stream_answer", fake_stream_answer)

    with TestClient(app) as client:
        login_response = client.post(
            "/api/auth/login",
            json=login_payload("partial-doc-user", "partial-doc-password"),
        )
        token = login_response.json()["access_token"]
        response = client.post(
            "/api/chat/stream",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "question": "What was EBITDA in 2024?",
                "use_user_documents": True,
                "session_id": f"partial-doc-{uuid.uuid4().hex}",
            },
        )

    assert response.status_code == 200
    assert "requested measure is not reported" in response.text
    assert "I searched the indexed uploaded documents" not in response.text
    assert generated["context_chunks"] == []
    assert generated["question"] == "What was EBITDA in 2024?"
    assert generated["status"].status == DocumentEvidenceStatusType.REQUESTED_METRIC_NOT_FOUND
    assert generated["status"].requested_metric == "EBITDA"
    assert generated["status"].requested_year == "2024"
    assert generated["status"].substitution_allowed is False
    assert "profit" not in "\n".join(generated["context_chunks"]).casefold()
    assert "upload" not in response.text.casefold()


def test_generic_requested_metric_status_covers_ebit_and_other_unsupported_metrics():
    request = SimpleNamespace(
        document_id="",
        filename="",
        use_user_documents=True,
        question="What was EBITDA in 2024?",
    )
    documents = [{"document_id": "doc-1", "filename": "report.pdf", "status": "indexed"}]

    assert chat_routes._question_needs_document_context(request) is True
    for question, metric in (
        ("What was EBIT in 2024?", "EBIT"),
        ("What was ROIC in 2024?", "ROIC"),
        ("What was free cash flow in 2024?", "free cash flow"),
    ):
        status = chat_routes._document_evidence_status_for_requested_metric(
            question,
            documents,
        )
        assert status is not None
        assert status.status == DocumentEvidenceStatusType.REQUESTED_METRIC_NOT_FOUND
        assert status.requested_metric == metric
        assert status.substitution_allowed is False

    explicit_status = chat_routes._document_evidence_status_for_requested_metric(
        "What was EBITDA in 2024?",
        documents,
        explicit_document_scope=True,
    )
    assert explicit_status is not None
    assert explicit_status.explicit_document_scope is True
    assert explicit_status.searched_scope == "selected_uploaded_document"
    assert chat_routes._document_evidence_status_for_requested_metric(
        "What was total revenue in 2024?",
        documents,
    ) is None


def test_supported_metric_after_document_entity_is_not_misclassified_as_unsupported():
    documents = [
        {
            "document_id": "shield-doc",
            "filename": "Shield-Plus.pdf",
            "status": "indexed",
        }
    ]

    for question in (
        "What was Shield Plus revenue in 2024?",
        "What was Shield-Plus revenue in 2024?",
        "What was Shield Plus profit before tax in 2024?",
    ):
        assert chat_routes._document_evidence_status_for_requested_metric(
            question,
            documents,
        ) is None

    unsupported = chat_routes._document_evidence_status_for_requested_metric(
        "What was Shield Plus EBITDA in 2024?",
        documents,
    )
    assert unsupported is not None
    assert unsupported.status == DocumentEvidenceStatusType.REQUESTED_METRIC_NOT_FOUND
    assert unsupported.requested_metric == "EBITDA"
    assert unsupported.searched_document_ids == ("shield-doc",)


def test_query_company_name_resolves_unique_indexed_document_scope():
    documents = [
        {
            "document_id": "shield-doc",
            "filename": "Shield-Plus.pdf",
            "status": "indexed",
        },
        {
            "document_id": "info-doc",
            "filename": "AGENSI PEKERJAAN INFO HOUSE.pdf",
            "status": "indexed",
        },
    ]

    assert chat_routes._resolve_query_scoped_document(
        "What was Shield Plus revenue in 2024?",
        documents,
    ) == documents[0]
    assert chat_routes._resolve_query_scoped_document(
        "What was Shield-Plus revenue in 2024?",
        documents,
    ) == documents[0]
    assert chat_routes._resolve_query_scoped_document(
        "What were Info House total assets in 2024?",
        documents,
    ) == documents[1]
    assert chat_routes._resolve_query_scoped_document(
        "What were total assets in 2024?",
        documents,
    ) is None


def test_chat_final_context_trace_preserves_supported_entity_metric_chunk_ids(monkeypatch):
    owner_user_id = "owner-parity"
    document_id = "7cad6f3c-b262-5f3e-82ba-08aa0ce66f31"
    document = {
        "document_id": document_id,
        "filename": "Shield-Plus.pdf",
        "status": "indexed",
    }
    other_document = {
        "document_id": "other-document",
        "filename": "Other Company.pdf",
        "status": "indexed",
    }
    record = {
        "id": 7004,
        "filename": "Shield-Plus.pdf",
        "document_id": document_id,
        "owner_user_id": owner_user_id,
        "chunk_index": 32,
        "page_number": 8,
        "char_start": 100,
        "char_end": 180,
        "source_type": "table",
        "table_index": 4,
        "section_heading": "Statement of Comprehensive Income",
        "content": "Revenue | 2024 | 25,258 | 2023 | 26,933",
        "vector_distance": 0.1,
        "vector_score": 0.91,
        "vector_rank": 1,
    }
    keyword_record = {
        key: value
        for key, value in record.items()
        if key not in {"vector_distance", "vector_score", "vector_rank"}
    }
    keyword_record.update({"keyword_score": 8.0, "keyword_rank": 1})
    trace_events = []
    generated = {}

    monkeypatch.setattr(
        "app.api.routes.chat.list_documents",
        lambda _owner: [document, other_document],
    )
    monkeypatch.setattr("app.api.routes.chat.get_extraction", lambda *_args: None)
    monkeypatch.setattr(
        "app.api.routes.chat.embed_text",
        lambda _query: [0.01] * settings.EMBEDDING_DIMENSION,
    )
    retrieval_scopes = []

    def fake_vector_search(**kwargs):
        retrieval_scopes.append(kwargs.get("document_id"))
        return [dict(record)] if kwargs.get("document_id") == document_id else []

    monkeypatch.setattr(
        "app.db.vector_store.search_vector_chunk_records",
        fake_vector_search,
    )
    monkeypatch.setattr(
        "app.db.vector_store.search_keyword_chunk_records",
        lambda **kwargs: (
            [dict(keyword_record)]
            if kwargs.get("document_id") == document_id
            else []
        ),
    )
    monkeypatch.setattr("app.api.routes.chat._recall_memory_context", lambda *_args: [])
    monkeypatch.setattr("app.api.routes.chat._store_memory_candidate", lambda *_args: None)
    monkeypatch.setattr(
        "app.api.routes.chat.log_event",
        lambda _logger, event, *args, **fields: trace_events.append((event, fields)),
    )

    def fake_stream(context_chunks, question, _history, **_kwargs):
        generated["context_chunks"] = context_chunks
        generated["question"] = question
        yield "Shield Plus reported revenue for 2024."

    monkeypatch.setattr("app.api.routes.chat.stream_answer", fake_stream)
    auth = AuthContext(
        token="parity-token",
        user=UserIdentity(
            user_id=owner_user_id,
            email="parity@example.com",
            display_name="Parity",
            is_admin=False,
            account_type="user",
        ),
    )
    app.dependency_overrides[require_normal_user] = lambda: auth

    try:
        with TestClient(app) as client:
            for payload in (
                {
                    "question": "What was Shield Plus revenue in 2024?",
                    "use_user_documents": True,
                },
                {
                    "question": "What was Shield-Plus revenue in 2024?",
                    "document_id": document_id,
                    "filename": "Shield-Plus.pdf",
                },
            ):
                response = client.post("/api/chat/stream", json=payload)
                assert response.status_code == 200
    finally:
        app.dependency_overrides.pop(require_normal_user, None)

    final_context_events = [
        fields for event, fields in trace_events if event == "chat.final_prompt_context"
    ]
    assert [event["chunk_ids"] for event in final_context_events] == [
        ["7004"],
        ["7004"],
    ]
    assert all(event["context_count"] == 1 for event in final_context_events)
    assert all(event["evidence_metadata"][0]["page_number"] == 8 for event in final_context_events)
    assert retrieval_scopes == [document_id, document_id]
    assert "25,258" in generated["context_chunks"][0]
    assert generated["question"] == "What was Shield-Plus revenue in 2024?"


def test_entity_year_without_metric_uses_matching_indexed_document_clarification():
    status = chat_routes._document_evidence_status_for_requested_metric(
        "What was BEZLIFE in 2024?",
        [
            {
                "document_id": "bezlife-doc",
                "filename": "bezlife-marketing-2024.pdf",
                "status": "indexed",
            }
        ],
    )

    assert status is not None
    assert status.status == DocumentEvidenceStatusType.METRIC_CLARIFICATION_NEEDED
    assert status.entity_reference == "BEZLIFE"
    assert status.searched_document_ids == ("bezlife-doc",)
    assert status.requested_metric is None


def test_no_indexed_document_requested_metric_does_not_create_not_found_status():
    assert chat_routes._document_evidence_status_for_requested_metric(
        "What was EBITDA in 2024?",
        [],
    ) is None


def test_document_evidence_generation_failure_fallback_uses_safe_requested_metric_wording():
    status = chat_routes._document_evidence_status_for_requested_metric(
        "What was EBITDA in 2024?",
        [{"document_id": "doc-1", "filename": "report.pdf", "status": "indexed"}],
    )

    assert status is not None
    fallback = chat_routes._safe_document_evidence_fallback(status)
    assert "could not find a reported EBITDA figure for 2024" in fallback
    assert "upload a document" not in fallback.casefold()
    assert "upload another" not in fallback.casefold()
    assert "No value was inferred, calculated, or substituted" in fallback


def test_chat_stream_allows_broad_summary_with_retrieved_context(monkeypatch):
    monkeypatch.setattr("app.core.config.settings.AUTH_USERNAME", "summary-user")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD", "summary-password")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD_HASH", "")
    monkeypatch.setattr(
        "app.api.routes.chat.embed_text",
        lambda _query: [0.01] * settings.EMBEDDING_DIMENSION,
    )
    monkeypatch.setattr(
        "app.api.routes.chat.search_hybrid_chunk_records",
        lambda **_kwargs: [
            {
                "id": 1,
                "filename": "report.pdf",
                "document_id": "doc-1",
                "owner_user_id": "user-1",
                "chunk_index": 0,
                "page_number": 1,
                "char_start": 0,
                "char_end": 80,
                "content": "Revenue was $10 million. Total assets were $42 million.",
                "hybrid_score": 0.016,
                "vector_score": 0.25,
            }
        ],
    )

    def fake_stream_answer(context_chunks, question, _history):
        assert question == "Summarize pdf"
        assert "Revenue was $10 million" in context_chunks[0]
        yield "The PDF reports revenue of $10 million and total assets of $42 million."

    monkeypatch.setattr("app.api.routes.chat.stream_answer", fake_stream_answer)

    with TestClient(app) as client:
        login_response = client.post(
            "/api/auth/login",
            json=login_payload("summary-user", "summary-password"),
        )
        token = login_response.json()["access_token"]
        response = client.post(
            "/api/chat/stream",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "question": "Summarize pdf",
                "filename": "report.pdf",
                "session_id": f"summary-{uuid.uuid4().hex}",
            },
        )

    assert response.status_code == 200
    assert "reports revenue of $10 million" in response.text
    assert "I don't have enough evidence" not in response.text


def test_chat_stream_allows_direct_fact_question_with_content_overlap(monkeypatch):
    monkeypatch.setattr("app.core.config.settings.AUTH_USERNAME", "assets-user")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD", "assets-password")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD_HASH", "")
    monkeypatch.setattr(
        "app.api.routes.chat.embed_text",
        lambda _query: [0.01] * settings.EMBEDDING_DIMENSION,
    )
    monkeypatch.setattr(
        "app.api.routes.chat.search_hybrid_chunk_records",
        lambda **_kwargs: [
            {
                "id": 1,
                "filename": "report.pdf",
                "document_id": "doc-1",
                "owner_user_id": "user-1",
                "chunk_index": 3,
                "page_number": 4,
                "char_start": 100,
                "char_end": 140,
                "content": "Total assets were $42 million.",
                "hybrid_score": 0.016,
                "vector_score": 0.45,
            }
        ],
    )

    def fake_stream_answer(context_chunks, question, _history):
        assert question == "What are the total assets?"
        assert "Total assets were $42 million" in context_chunks[0]
        yield "Total assets were $42 million."

    monkeypatch.setattr("app.api.routes.chat.stream_answer", fake_stream_answer)

    with TestClient(app) as client:
        login_response = client.post(
            "/api/auth/login",
            json=login_payload("assets-user", "assets-password"),
        )
        token = login_response.json()["access_token"]
        response = client.post(
            "/api/chat/stream",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "question": "What are the total assets?",
                "filename": "report.pdf",
                "session_id": f"assets-{uuid.uuid4().hex}",
            },
        )

    assert response.status_code == 200
    assert "Total assets were $42 million." in response.text
    assert "I don't have enough evidence" not in response.text


def test_chat_stream_passes_extraction_metadata_to_answer_generation(monkeypatch):
    monkeypatch.setattr("app.core.config.settings.AUTH_USERNAME", "metadata-chat-user")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD", "metadata-chat-password")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD_HASH", "")
    monkeypatch.setattr(
        "app.api.routes.chat.embed_text",
        lambda _query: [0.01] * settings.EMBEDDING_DIMENSION,
    )
    extraction_document_id = "11111111-1111-1111-1111-111111111111"
    metadata_calls = []

    def fake_search_hybrid_chunk_records(
        query,
        query_embedding,
        filename,
        top_k,
        owner_user_id,
        document_id=None,
    ):
        return [
            {
                "id": 1,
                "filename": "report.pdf",
                "document_id": extraction_document_id,
                "owner_user_id": owner_user_id,
                "chunk_index": 3,
                "page_number": 4,
                "char_start": 100,
                "char_end": 140,
                "content": "Total assets were RM 42,000.",
                "hybrid_score": 0.016,
                "vector_score": 0.45,
            }
        ]

    def fake_get_extraction(found_document_id, owner_user_id):
        metadata_calls.append((found_document_id, owner_user_id))
        return {
            "document_id": found_document_id,
            "owner_user_id": owner_user_id,
            "status": "partial",
            "data": {"currency": "MYR", "unit_scale": None},
            "error_message": None,
        }

    def fake_stream_answer(
        context_chunks,
        question,
        _history,
        memory_context=None,
        context_status="strong",
        financial_metadata=None,
    ):
        assert question == "What are the total assets?"
        assert "Total assets were RM 42,000" in context_chunks[0]
        assert memory_context == []
        assert context_status == "strong"
        assert financial_metadata == {"currency": "MYR", "unit_scale": None}
        yield "Total assets were 42,000. Amounts are in MYR."

    monkeypatch.setattr(
        "app.api.routes.chat.search_hybrid_chunk_records",
        fake_search_hybrid_chunk_records,
    )
    monkeypatch.setattr("app.api.routes.chat.get_extraction", fake_get_extraction)
    monkeypatch.setattr("app.api.routes.chat.stream_answer", fake_stream_answer)

    with TestClient(app) as client:
        login_response = client.post(
            "/api/auth/login",
            json=login_payload("metadata-chat-user", "metadata-chat-password"),
        )
        token = login_response.json()["access_token"]
        user_id = login_response.json()["user"]["user_id"]
        response = client.post(
            "/api/chat/stream",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "question": "What are the total assets?",
                "filename": "report.pdf",
                "session_id": f"metadata-chat-{uuid.uuid4().hex}",
            },
        )

    assert response.status_code == 200
    assert "Amounts are in MYR" in response.text
    assert metadata_calls == [(extraction_document_id, user_id)]


def test_chat_stream_allows_multi_chunk_supported_question(monkeypatch):
    monkeypatch.setattr("app.core.config.settings.AUTH_USERNAME", "multi-support-user")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD", "multi-support-password")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD_HASH", "")
    monkeypatch.setattr(
        "app.api.routes.chat.embed_text",
        lambda _query: [0.01] * settings.EMBEDDING_DIMENSION,
    )
    monkeypatch.setattr(
        "app.api.routes.chat.search_hybrid_chunk_records",
        lambda **_kwargs: [
            {
                "id": 1,
                "filename": "report.pdf",
                "document_id": "doc-1",
                "owner_user_id": "user-1",
                "chunk_index": 1,
                "page_number": 2,
                "char_start": 0,
                "char_end": 80,
                "content": "The business strategy focuses on enterprise customers.",
                "hybrid_score": 0.014,
                "vector_score": 0.22,
            },
            {
                "id": 2,
                "filename": "report.pdf",
                "document_id": "doc-1",
                "owner_user_id": "user-1",
                "chunk_index": 5,
                "page_number": 8,
                "char_start": 200,
                "char_end": 280,
                "content": "Customer concentration is described as a risk factor.",
                "hybrid_score": 0.013,
                "vector_score": 0.2,
            },
        ],
    )

    def fake_stream_answer(context_chunks, question, _history):
        assert question == "Explain business strategy and customer risks"
        assert len(context_chunks) == 2
        assert "business strategy" in context_chunks[0]
        assert "risk factor" in context_chunks[1]
        yield "The document links strategy to enterprise customers and notes customer concentration risk."

    monkeypatch.setattr("app.api.routes.chat.stream_answer", fake_stream_answer)

    with TestClient(app) as client:
        login_response = client.post(
            "/api/auth/login",
            json=login_payload("multi-support-user", "multi-support-password"),
        )
        token = login_response.json()["access_token"]
        response = client.post(
            "/api/chat/stream",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "question": "Explain business strategy and customer risks",
                "filename": "report.pdf",
                "session_id": f"multi-support-{uuid.uuid4().hex}",
            },
        )

    assert response.status_code == 200
    assert "customer concentration risk" in response.text
    assert "I don't have enough evidence" not in response.text


def test_legacy_extract_returns_insufficient_evidence_for_weak_retrieval(monkeypatch):
    monkeypatch.setattr("app.core.config.settings.AUTH_USERNAME", "weak-extract-user")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD", "weak-extract-password")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD_HASH", "")
    monkeypatch.setattr(
        "app.api.routes.chat.embed_text",
        lambda _query: [0.01] * settings.EMBEDDING_DIMENSION,
    )
    monkeypatch.setattr(
        "app.api.routes.chat.search_hybrid_chunk_records",
        lambda **_kwargs: [
            {
                "id": 1,
                "filename": "report.pdf",
                "document_id": "doc-1",
                "owner_user_id": "user-1",
                "chunk_index": 0,
                "page_number": 1,
                "char_start": 0,
                "char_end": 50,
                "content": "The lease footnote discusses office space.",
                "hybrid_score": 0.01,
                "vector_score": 0.1,
            }
        ],
    )
    monkeypatch.setattr(
        "app.api.routes.chat.extract_financial_json",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("extraction generation should not run for weak retrieval")
        ),
    )

    with TestClient(app) as client:
        login_response = client.post(
            "/api/auth/login",
            json=login_payload("weak-extract-user", "weak-extract-password"),
        )
        token = login_response.json()["access_token"]
        response = client.post(
            "/api/chat/extract",
            headers={"Authorization": f"Bearer {token}"},
            json={"instruction": "extract revenue", "filename": "report.pdf"},
        )

    assert response.status_code == 422
    assert response.json()["detail"].startswith("I don't have enough evidence")


def test_chat_sessions_route_lists_only_authenticated_user_sessions(monkeypatch):
    monkeypatch.setattr(
        "app.api.routes.chat.stream_answer",
        lambda _context, _question, _history: iter(["Session answer."]),
    )
    monkeypatch.setattr(
        "app.api.routes.chat.retrieve_context",
        lambda *_args, **_kwargs: ["Document context."],
    )

    first_session_id = f"session-list-a-{uuid.uuid4().hex}"
    second_session_id = f"session-list-b-{uuid.uuid4().hex}"

    with TestClient(app) as client:
        first_headers = login_headers(client, monkeypatch, "chat-list-a", "password-a")
        first_stream = client.post(
            "/api/chat/stream",
            headers=first_headers,
            json={
                "question": "First user's question",
                "filename": "first.pdf",
                "document_id": "11111111-1111-1111-1111-111111111111",
                "session_id": first_session_id,
            },
        )

        second_headers = login_headers(client, monkeypatch, "chat-list-b", "password-b")
        second_stream = client.post(
            "/api/chat/stream",
            headers=second_headers,
            json={"question": "Second user's question", "session_id": second_session_id},
        )
        first_stream_text = first_stream.text
        second_stream_text = second_stream.text

        first_list = client.get("/api/chat/sessions", headers=first_headers)
        second_list = client.get("/api/chat/sessions", headers=second_headers)

    assert first_stream.status_code == 200
    assert second_stream.status_code == 200
    assert '"content": "Session answer."' in first_stream_text
    assert '"content": "Session answer."' in second_stream_text
    assert first_list.status_code == 200
    assert second_list.status_code == 200

    first_sessions = first_list.json()["sessions"]
    second_sessions = second_list.json()["sessions"]
    assert any(session["id"] == first_session_id for session in first_sessions)
    assert all(session["id"] != first_session_id for session in second_sessions)
    first_session = next(session for session in first_sessions if session["id"] == first_session_id)
    assert first_session["title"] == "First user's question"
    assert first_session["document_id"] == "11111111-1111-1111-1111-111111111111"
    assert first_session["documentName"] == "first.pdf"


def test_delete_chat_session_is_scoped_to_authenticated_user(monkeypatch):
    deleted = []

    def fake_clear_history(session_id, user_id):
        deleted.append((session_id, user_id))

    monkeypatch.setattr("app.api.routes.chat.clear_history", fake_clear_history)
    session_id = f"delete-chat-{uuid.uuid4().hex}"

    with TestClient(app) as client:
        headers = login_headers(client, monkeypatch, "delete-chat-user", "password")
        response = client.delete(
            f"/api/chat/sessions/{session_id}",
            headers=headers,
        )

    assert response.status_code == 200
    assert response.json()["session_id"] == session_id
    assert deleted == [(session_id, user_id_for_email(email_for("delete-chat-user")))]


def test_chat_sessions_reload_switch_and_stay_deleted(monkeypatch):
    monkeypatch.setattr("app.core.config.settings.AUTH_USERNAME", "persist-chat-user")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD", "persist-chat-password")
    monkeypatch.setattr("app.core.config.settings.AUTH_PASSWORD_HASH", "")
    monkeypatch.setattr("app.api.routes.chat.stream_answer", lambda _context, question, _history: iter([f"Answer: {question}"]))
    monkeypatch.setattr(session_service, "_redis", FailingRedis())
    session_service._memory_histories.clear()
    session_service._memory_sessions.clear()

    first_session_id = f"persist-chat-a-{uuid.uuid4().hex}"
    second_session_id = f"persist-chat-b-{uuid.uuid4().hex}"

    with TestClient(app) as client:
        login_response = client.post(
            "/api/auth/login",
            json=login_payload("persist-chat-user", "persist-chat-password"),
        )
        token = login_response.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        first_stream = client.post(
            "/api/chat/stream",
            headers=headers,
            json={"question": "First chat", "session_id": first_session_id},
        )
        second_stream = client.post(
            "/api/chat/stream",
            headers=headers,
            json={"question": "Second chat", "session_id": second_session_id},
        )
        session_list = client.get("/api/chat/sessions", headers=headers)
        first_history = client.get(f"/api/chat/history/{first_session_id}", headers=headers)
        delete_response = client.delete(f"/api/chat/sessions/{first_session_id}", headers=headers)
        post_delete_list = client.get("/api/chat/sessions", headers=headers)
        deleted_history = client.get(f"/api/chat/history/{first_session_id}", headers=headers)
        second_history = client.get(f"/api/chat/history/{second_session_id}", headers=headers)

    assert first_stream.status_code == 200
    assert second_stream.status_code == 200
    assert session_list.status_code == 200
    assert {session["id"] for session in session_list.json()["sessions"]} >= {
        first_session_id,
        second_session_id,
    }
    assert first_history.json()["messages"] == [
        {"role": "user", "content": "First chat"},
        {"role": "assistant", "content": "Answer: First chat"},
    ]
    assert delete_response.status_code == 200
    assert first_session_id not in {
        session["id"] for session in post_delete_list.json()["sessions"]
    }
    assert second_session_id in {
        session["id"] for session in post_delete_list.json()["sessions"]
    }
    assert deleted_history.json()["messages"] == []
    assert second_history.json()["messages"] == [
        {"role": "user", "content": "Second chat"},
        {"role": "assistant", "content": "Answer: Second chat"},
    ]


def test_chat_stream_uses_deterministic_single_document_analysis_path(monkeypatch):
    auth = analysis_auth("analysis-single")
    documents = [
        {"document_id": "doc-1", "filename": "one.pdf", "status": "indexed"},
        {"document_id": "doc-queued", "filename": "queued.pdf", "status": "queued"},
    ]
    analysis_calls = []
    analysis = SimpleNamespace(
        coverage=SimpleNamespace(
            indexed_document_count=1,
            documents_with_evidence=1,
            documents_with_paired_metrics=1,
            metric_pairs_per_document={"doc-1": 3},
            complete=False,
        ),
        context_chunks=[
            "DETERMINISTIC FINANCIAL ANALYSIS EVIDENCE",
            "Document: doc-1; Metric=revenue; 2024=120; 2023=100; change=20",
        ],
        document_ids=("doc-1",),
        documents=[
            SimpleNamespace(
                metric_changes=[],
                diagnostics=SimpleNamespace(
                    chunks_inspected=12,
                    metrics_attempted=8,
                    metrics_with_evidence=3,
                    paired_metrics_found=3,
                )
            )
        ],
    )
    monkeypatch.setattr("app.api.routes.chat.list_documents", lambda _owner: documents)
    monkeypatch.setattr("app.api.routes.chat.get_extraction", lambda *_args: None)
    monkeypatch.setattr(
        "app.api.routes.chat.retrieve_context",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("generic retrieval should not run")
        ),
    )

    def fake_build(owner_user_id, indexed_documents, requested_metrics=None):
        analysis_calls.append((owner_user_id, indexed_documents, requested_metrics))
        return analysis

    def fake_stream(
        context_chunks,
        question,
        _history,
        memory_context=None,
        context_status="strong",
        financial_metadata=None,
    ):
        assert context_chunks == analysis.context_chunks
        assert question == SINGLE_ANALYSIS_PROMPT
        assert memory_context == []
        assert context_status == "partial"
        assert financial_metadata == {"currency": None, "unit_scale": None}
        yield "Revenue increased by 20 among the supported metrics."

    monkeypatch.setattr("app.api.routes.chat.build_financial_analysis", fake_build)
    monkeypatch.setattr("app.api.routes.chat.stream_answer", fake_stream)
    monkeypatch.setattr("app.api.routes.chat._recall_memory_context", lambda *_args: [])
    monkeypatch.setattr("app.api.routes.chat._store_memory_candidate", lambda *_args: None)
    app.dependency_overrides[require_normal_user] = lambda: auth

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/chat/stream",
                json={"question": SINGLE_ANALYSIS_PROMPT, "use_user_documents": True},
            )
    finally:
        app.dependency_overrides.pop(require_normal_user, None)

    assert response.status_code == 200
    assert "Revenue increased by 20" in response.text
    assert len(analysis_calls) == 1
    assert analysis_calls[0][1] == [documents[0]]
    assert analysis_calls[0][2] is None


def test_chat_stream_generates_from_realistic_v2_analysis_chunks(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="app.api.routes.chat")
    auth = analysis_auth("analysis-v2")
    documents = [{"document_id": "doc-v2", "filename": "fine-batik.pdf", "status": "indexed"}]
    chunks = [
        {
            "chunk_index": 68,
            "page_number": 14,
            "source_type": "table",
            "table_index": 5,
            "section_heading": "Statement of Comprehensive Income",
            "content": "\n".join(
                [
                    "Years: 2023 | 2024",
                    "Header: NOTES | 2024 RM | 2023 RM",
                    "Metric: Turnover",
                    "Values: 10 | 6,715 | 56,984",
                ]
            ),
        }
    ]
    monkeypatch.setattr("app.api.routes.chat.list_documents", lambda _owner: documents)
    monkeypatch.setattr(
        "app.services.financial_analysis.get_chunk_records_by_document",
        lambda document_id, owner_user_id: chunks if (document_id, owner_user_id) == ("doc-v2", auth.user.user_id) else [],
    )
    monkeypatch.setattr("app.api.routes.chat.get_extraction", lambda *_args: None)
    monkeypatch.setattr(
        "app.api.routes.chat.retrieve_context",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("generic retrieval should not run")
        ),
    )
    monkeypatch.setattr("app.api.routes.chat._recall_memory_context", lambda *_args: [])
    monkeypatch.setattr("app.api.routes.chat._store_memory_candidate", lambda *_args: None)

    def fake_stream(context_chunks, question, _history, context_status="strong", **_kwargs):
        assert question == SINGLE_ANALYSIS_PROMPT
        assert context_status == "partial"
        assert any("Metric=revenue; 2024=6715; 2023=56984" in chunk for chunk in context_chunks)
        yield "Among the supported metrics, turnover decreased."

    monkeypatch.setattr("app.api.routes.chat.stream_answer", fake_stream)
    app.dependency_overrides[require_normal_user] = lambda: auth

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/chat/stream",
                json={"question": SINGLE_ANALYSIS_PROMPT, "use_user_documents": True},
            )
    finally:
        app.dependency_overrides.pop(require_normal_user, None)

    assert response.status_code == 200
    assert "turnover decreased" in response.text
    assert "| Metric | 2024 | 2023 | Absolute change | Percentage change | Interpretation | Currency | Unit | Source |" in response.text
    assert "chat.financial_analysis_generation_started" in caplog.text
    events = [
        json.loads(record.message)
        for record in caplog.records
        if record.name == "app.api.routes.chat"
    ]
    analytical_event = next(
        event
        for event in events
        if event["event"] == "chat.financial_analysis_generation_started"
    )
    assert analytical_event["financial_intent"] == "single_doc_analysis"
    assert analytical_event["financial_scope"] == "single_document"
    assert analytical_event["selected_document_count"] == 1
    assert analytical_event["paired_metrics_found"] == 1
    assert analytical_event["generation_called"] is True
    assert "content" not in analytical_event
    assert "embedding" not in analytical_event


def test_chat_stream_uses_owner_scoped_multi_document_analysis_path(monkeypatch):
    auth = analysis_auth("analysis-multi")
    documents = [
        {"document_id": "doc-1", "filename": "one.pdf", "status": "indexed"},
        {"document_id": "doc-2", "filename": "two.pdf", "status": "indexed"},
    ]
    analysis = SimpleNamespace(
        coverage=SimpleNamespace(
            indexed_document_count=2,
            documents_with_evidence=2,
            documents_with_paired_metrics=2,
            metric_pairs_per_document={"doc-1": 2, "doc-2": 1},
            complete=False,
        ),
        context_chunks=[
            "Do not name an overall winning company.",
            "Document: doc-1; Metric=revenue; change=20",
            "Document: doc-2; Metric=revenue; change=10",
        ],
        document_ids=("doc-1", "doc-2"),
        documents=[
            SimpleNamespace(
                metric_changes=[],
                diagnostics=SimpleNamespace(
                    chunks_inspected=10,
                    metrics_attempted=8,
                    metrics_with_evidence=2,
                    paired_metrics_found=2,
                )
            ),
            SimpleNamespace(
                metric_changes=[],
                diagnostics=SimpleNamespace(
                    chunks_inspected=8,
                    metrics_attempted=8,
                    metrics_with_evidence=1,
                    paired_metrics_found=1,
                )
            ),
        ],
    )
    monkeypatch.setattr("app.api.routes.chat.list_documents", lambda _owner: documents)
    monkeypatch.setattr("app.api.routes.chat.get_extraction", lambda *_args: None)
    monkeypatch.setattr(
        "app.api.routes.chat.retrieve_context",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("generic retrieval should not run")
        ),
    )
    monkeypatch.setattr(
        "app.api.routes.chat.build_financial_analysis",
        lambda *_args, **_kwargs: analysis,
    )

    def fake_stream(context_chunks, question, _history, **_kwargs):
        assert context_chunks == analysis.context_chunks
        assert question == MULTI_ANALYSIS_PROMPT
        yield "The supported changes are separated by document; coverage is incomplete."

    monkeypatch.setattr("app.api.routes.chat.stream_answer", fake_stream)
    monkeypatch.setattr("app.api.routes.chat._recall_memory_context", lambda *_args: [])
    monkeypatch.setattr("app.api.routes.chat._store_memory_candidate", lambda *_args: None)
    app.dependency_overrides[require_normal_user] = lambda: auth

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/chat/stream",
                json={"question": MULTI_ANALYSIS_PROMPT, "use_user_documents": True},
            )
    finally:
        app.dependency_overrides.pop(require_normal_user, None)

    assert response.status_code == 200
    assert "coverage is incomplete" in response.text


def test_chat_stream_does_not_generate_when_analysis_has_no_paired_metrics(monkeypatch):
    auth = analysis_auth("analysis-empty")
    documents = [
        {"document_id": "doc-1", "filename": "one.pdf", "status": "indexed"},
    ]
    analysis = SimpleNamespace(
        coverage=SimpleNamespace(
            indexed_document_count=1,
            documents_with_evidence=1,
            documents_with_paired_metrics=0,
            metric_pairs_per_document={"doc-1": 0},
            complete=False,
        ),
        context_chunks=["Coverage is insufficient."],
        document_ids=(),
        documents=[
            SimpleNamespace(
                metric_changes=[],
                diagnostics=SimpleNamespace(
                    chunks_inspected=6,
                    metrics_attempted=8,
                    metrics_with_evidence=0,
                    paired_metrics_found=0,
                )
            )
        ],
    )
    monkeypatch.setattr("app.api.routes.chat.list_documents", lambda _owner: documents)
    monkeypatch.setattr(
        "app.api.routes.chat.build_financial_analysis",
        lambda *_args, **_kwargs: analysis,
    )
    monkeypatch.setattr(
        "app.api.routes.chat.stream_answer",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("generation should not run")
        ),
    )
    app.dependency_overrides[require_normal_user] = lambda: auth

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/chat/stream",
                json={"question": SINGLE_ANALYSIS_PROMPT, "use_user_documents": True},
            )
    finally:
        app.dependency_overrides.pop(require_normal_user, None)

    assert response.status_code == 200
    assert "I don't have enough evidence" in response.text


def test_canonical_one_document_query_uses_implicit_scope_and_partial_quantitative_analysis(
    monkeypatch,
):
    auth = analysis_auth("implicit-sole")
    document = {
        "document_id": "bezlife",
        "filename": "BEZLIFE MARKETING SDN BHD.pdf",
        "status": "indexed",
    }
    chunks = [
        {
            "chunk_index": 60,
            "page_number": 13,
            "source_type": "table",
            "table_index": 4,
            "section_heading": "Statement of Financial Position as at 31 December 2024",
            "content": "\n".join(
                [
                    "Header: NOTES | 2024 RM | COMPARATIVE RM",
                    "Metric: TOTAL ASSETS",
                    "Values: 214,624 | 300",
                    "Metric: Total current liabilities",
                    "Values: 114,071 | 3,297",
                    "Metric: Other payables and accruals",
                    "Values: 5 | 63,381 | 1,398",
                ]
            ),
        },
        {
            "chunk_index": 67,
            "page_number": 14,
            "source_type": "table",
            "table_index": 5,
            "section_heading": "Statement of Comprehensive Income for the year ended 31 December 2024",
            "content": "\n".join(
                [
                    "Header: NOTES | 2024 RM",
                    "Metric: Turnover",
                    "Values: 7 | 884,596",
                    "Metric: Profit / (Loss) before taxation",
                    "Values: 8 | 128,242 | (3,097)",
                ]
            ),
        },
    ]
    question = (
        "Compare the company's 2024 and 2023 financial performance using revenue, "
        "profit or loss before tax, total assets and major liabilities. Highlight the "
        "most important changes."
    )
    events = []

    monkeypatch.setattr(chat_routes, "list_documents", lambda _owner: [document])
    monkeypatch.setattr(chat_routes, "get_extraction", lambda *_args: None)
    monkeypatch.setattr(
        "app.services.financial_analysis.get_chunk_records_by_document",
        lambda document_id, owner_user_id: chunks
        if (document_id, owner_user_id) == ("bezlife", auth.user.user_id)
        else [],
    )
    monkeypatch.setattr(
        chat_routes,
        "retrieve_context",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("generic retrieval should not run")
        ),
    )
    monkeypatch.setattr(chat_routes, "_recall_memory_context", lambda *_args: [])
    monkeypatch.setattr(chat_routes, "_store_memory_candidate", lambda *_args: None)
    monkeypatch.setattr(
        chat_routes,
        "log_event",
        lambda _logger, event, *args, **fields: events.append((event, fields)),
    )

    def fake_stream(context_chunks, received_question, _history, **kwargs):
        assert received_question == question
        assert kwargs["bounded_financial_analysis"] is True
        combined = "\n".join(context_chunks)
        assert "Metric=profit before tax; 2024=128242; 2023=-3097" in combined
        assert "Metric=revenue; 2024=884596; 2023=not available" in combined
        yield "The supported figures are shown above; revenue's 2023 comparator is unavailable."

    monkeypatch.setattr(chat_routes, "stream_answer", fake_stream)
    app.dependency_overrides[require_normal_user] = lambda: auth

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/chat/stream",
                json={"question": question, "use_user_documents": True},
            )
    finally:
        app.dependency_overrides.pop(require_normal_user, None)

    assert response.status_code == 200
    assert "| revenue | 884,596 | not available |" in response.text
    assert "| profit before tax | 128,242 | -3,097 |" in response.text
    assert "Unavailable requested metrics: total liabilities" in response.text
    assert "I don't have enough evidence" not in response.text
    scope_event = next(fields for event, fields in events if event == "chat.retrieval_scope_resolved")
    orchestration = next(fields for event, fields in events if event == "chat.orchestration_resolved")
    assert scope_event["scope_source"] == "implicit_sole_document"
    assert orchestration["resolved_document_ids"] == ["bezlife"]
    assert orchestration["deterministic_analysis_called"] is True
    assert orchestration["generic_retrieval_called"] is False


def test_ambiguous_company_analysis_with_multiple_documents_requests_document_clarification(
    monkeypatch,
):
    auth = analysis_auth("document-clarification")
    documents = [
        {"document_id": "doc-1", "filename": "One Company.pdf", "status": "indexed"},
        {"document_id": "doc-2", "filename": "Two Company.pdf", "status": "indexed"},
    ]
    monkeypatch.setattr(chat_routes, "list_documents", lambda _owner: documents)
    monkeypatch.setattr(
        chat_routes,
        "build_financial_analysis",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("analysis should wait for document clarification")
        ),
    )
    monkeypatch.setattr(
        chat_routes,
        "retrieve_context",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("generic retrieval should not run")
        ),
    )
    monkeypatch.setattr(chat_routes, "_recall_memory_context", lambda *_args: [])
    monkeypatch.setattr(chat_routes, "_store_memory_candidate", lambda *_args: None)

    def fake_stream(_context, _question, _history, document_evidence_status=None, **_kwargs):
        assert document_evidence_status.status.value == "document_clarification_needed"
        yield "Which uploaded company should I analyze?"

    monkeypatch.setattr(chat_routes, "stream_answer", fake_stream)
    app.dependency_overrides[require_normal_user] = lambda: auth

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/chat/stream",
                json={
                    "question": "Compare the company's 2024 and 2023 financial performance.",
                    "use_user_documents": True,
                },
            )
    finally:
        app.dependency_overrides.pop(require_normal_user, None)

    assert response.status_code == 200
    assert "Which uploaded company" in response.text


def test_complete_stream_persists_exact_content_and_returns_persisted_final_payload(monkeypatch):
    from app.services.llm_service import GenerationDiagnostics

    auth = analysis_auth("complete-stream")
    monkeypatch.setattr(session_service, "_redis", FailingRedis())
    session_service._memory_histories.clear()
    session_service._memory_sessions.clear()
    monkeypatch.setattr(chat_routes, "_recall_memory_context", lambda *_args: [])
    monkeypatch.setattr(chat_routes, "_store_memory_candidate", lambda *_args: None)

    def complete_stream(*_args, **_kwargs):
        yield "Complete "
        yield "answer."
        return GenerationDiagnostics.completed_for_test("Complete answer.")

    monkeypatch.setattr(chat_routes, "stream_answer", complete_stream)
    app.dependency_overrides[require_normal_user] = lambda: auth
    session_id = f"complete-stream-{uuid.uuid4().hex}"

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/chat/stream",
                json={"question": "Hello", "session_id": session_id},
            )
    finally:
        app.dependency_overrides.pop(require_normal_user, None)

    payloads = _sse_json_payloads(response.text)
    done = next(payload for payload in payloads if payload.get("type") == "done")
    history = session_service.get_history(session_id, auth.user.user_id)
    assert done["completion_status"] == "completed"
    assert done["content"] == "Complete answer."
    assert done["persisted_content_length"] == len("Complete answer.")
    assert history[-1]["content"] == done["content"]
    assert session_service.list_sessions(auth.user.user_id)[0]["status"] == "idle"


def test_length_finish_reason_is_persisted_and_emitted_as_interrupted(monkeypatch):
    from app.services.llm_service import GenerationDiagnostics

    auth = analysis_auth("length-stream")
    monkeypatch.setattr(session_service, "_redis", FailingRedis())
    session_service._memory_histories.clear()
    session_service._memory_sessions.clear()
    monkeypatch.setattr(chat_routes, "_recall_memory_context", lambda *_args: [])
    monkeypatch.setattr(chat_routes, "_store_memory_candidate", lambda *_args: None)
    events = []
    monkeypatch.setattr(
        chat_routes,
        "log_event",
        lambda _logger, event, *args, **fields: events.append((event, fields)),
    )

    def length_stream(*_args, **_kwargs):
        yield "| Profit"
        return GenerationDiagnostics.interrupted_for_test(
            "| Profit",
            finish_reason="length",
        )

    monkeypatch.setattr(chat_routes, "stream_answer", length_stream)
    app.dependency_overrides[require_normal_user] = lambda: auth
    session_id = f"length-stream-{uuid.uuid4().hex}"

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/chat/stream",
                json={"question": "Compare reports", "session_id": session_id},
            )
    finally:
        app.dependency_overrides.pop(require_normal_user, None)

    payloads = _sse_json_payloads(response.text)
    error = next(payload for payload in payloads if payload.get("type") == "error")
    history = session_service.get_history(session_id, auth.user.user_id)
    assert not any(payload.get("type") == "done" for payload in payloads)
    assert error["completion_status"] == "interrupted"
    assert error["finish_reason"] == "length"
    assert error["partial"] is True
    assert error["content"] == history[-1]["content"]
    assert history[-1]["content"].endswith(session_service.INTERRUPTED_MESSAGE)
    assert session_service.list_sessions(auth.user.user_id)[0]["status"] == "interrupted"
    diagnostic = next(fields for event, fields in events if event == "chat.stream_interrupted")
    assert diagnostic["provider_finish_reason"] == "length"
    assert diagnostic["output_token_limit"] == 1024
    assert diagnostic["accumulated_output_character_count"] == len("| Profit")
    assert diagnostic["persisted_assistant_message_character_count"] == len(history[-1]["content"])
    assert diagnostic["timeout"] is False
    assert diagnostic["disconnect"] is False
    assert not ({"content", "prompt", "financial_values", "credentials", "tokens"} & diagnostic.keys())


def test_length_limited_bounded_analysis_replaces_partial_narrative_with_complete_deterministic_fallback(
    monkeypatch,
):
    from app.services.llm_service import GenerationDiagnostics

    auth = analysis_auth("bounded-length-fallback")
    documents = [
        {"document_id": "doc-1", "filename": "one.pdf", "status": "indexed"},
        {"document_id": "doc-2", "filename": "two.pdf", "status": "indexed"},
    ]
    analysis = SimpleNamespace(
        coverage=SimpleNamespace(
            indexed_document_count=2,
            documents_with_evidence=2,
            documents_with_paired_metrics=2,
            metric_pairs_per_document={"doc-1": 1, "doc-2": 1},
            complete=False,
        ),
        context_chunks=["DETERMINISTIC FINANCIAL ANALYSIS EVIDENCE"],
        document_ids=("doc-1", "doc-2"),
        documents=[
            SimpleNamespace(
                metric_changes=[],
                diagnostics=SimpleNamespace(
                    chunks_inspected=2,
                    metrics_attempted=2,
                    metrics_with_evidence=2,
                    paired_metrics_found=1,
                ),
            ),
            SimpleNamespace(
                metric_changes=[],
                diagnostics=SimpleNamespace(
                    chunks_inspected=2,
                    metrics_attempted=2,
                    metrics_with_evidence=2,
                    paired_metrics_found=1,
                ),
            ),
        ],
    )
    events = []
    monkeypatch.setattr(session_service, "_redis", FailingRedis())
    session_service._memory_histories.clear()
    session_service._memory_sessions.clear()
    monkeypatch.setattr(chat_routes, "list_documents", lambda _owner: documents)
    monkeypatch.setattr(chat_routes, "get_extraction", lambda *_args: None)
    monkeypatch.setattr(chat_routes, "build_financial_analysis", lambda *_args, **_kwargs: analysis)
    monkeypatch.setattr(
        chat_routes,
        "format_analysis_markdown_tables",
        lambda *_args, **_kwargs: (
            "### One\n\n| Metric | 2024 |\n| --- | ---: |\n| revenue | 10 |\n"
        ),
    )
    monkeypatch.setattr(chat_routes, "_recall_memory_context", lambda *_args: [])
    monkeypatch.setattr(chat_routes, "_store_memory_candidate", lambda *_args: None)
    monkeypatch.setattr(
        chat_routes,
        "log_event",
        lambda _logger, event, *args, **fields: events.append((event, fields)),
    )

    def length_stream(*_args, **_kwargs):
        yield "partial narrative that must not become the completed response"
        return GenerationDiagnostics.interrupted_for_test(
            "partial narrative that must not become the completed response",
            finish_reason="length",
        )

    monkeypatch.setattr(chat_routes, "stream_answer", length_stream)
    app.dependency_overrides[require_normal_user] = lambda: auth
    session_id = f"bounded-length-fallback-{uuid.uuid4().hex}"

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/chat/stream",
                json={
                    "question": MULTI_ANALYSIS_PROMPT,
                    "use_user_documents": True,
                    "session_id": session_id,
                },
            )
    finally:
        app.dependency_overrides.pop(require_normal_user, None)

    payloads = _sse_json_payloads(response.text)
    done = next(payload for payload in payloads if payload.get("type") == "done")
    history = session_service.get_history(session_id, auth.user.user_id)
    assert not any(payload.get("type") == "error" for payload in payloads)
    assert done["completion_status"] == "completed"
    assert done["provider_finish_reason"] == "length"
    assert done["deterministic_fallback_used"] is True
    assert "partial narrative" not in done["content"]
    assert "Interpretation:" in done["content"]
    assert done["content"] == history[-1]["content"]
    assert session_service.list_sessions(auth.user.user_id)[0]["status"] == "idle"
    diagnostic = next(
        fields
        for event, fields in events
        if event == "chat.stream_completed_with_deterministic_fallback"
    )
    assert diagnostic["provider_finish_reason"] == "length"
    assert diagnostic["completion_status"] == "completed_with_deterministic_fallback"
    assert diagnostic["persistence_matches_accumulated_output"] is True


def test_incomplete_markdown_is_not_marked_complete_even_after_provider_stop(monkeypatch):
    from app.services.llm_service import GenerationDiagnostics

    auth = analysis_auth("markdown-interrupted")
    monkeypatch.setattr(session_service, "_redis", FailingRedis())
    session_service._memory_histories.clear()
    session_service._memory_sessions.clear()
    monkeypatch.setattr(chat_routes, "_recall_memory_context", lambda *_args: [])
    monkeypatch.setattr(chat_routes, "_store_memory_candidate", lambda *_args: None)

    def malformed_stream(*_args, **_kwargs):
        yield "| Metric | 2024 |\n| --- | ---: |\n| Profit"
        return GenerationDiagnostics.completed_for_test(
            "| Metric | 2024 |\n| --- | ---: |\n| Profit"
        )

    monkeypatch.setattr(chat_routes, "stream_answer", malformed_stream)
    app.dependency_overrides[require_normal_user] = lambda: auth
    session_id = f"markdown-interrupted-{uuid.uuid4().hex}"

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/chat/stream",
                json={"question": "Format a table", "session_id": session_id},
            )
    finally:
        app.dependency_overrides.pop(require_normal_user, None)

    payloads = _sse_json_payloads(response.text)
    assert not any(payload.get("type") == "done" for payload in payloads)
    error = next(payload for payload in payloads if payload.get("type") == "error")
    assert error["completion_status"] == "interrupted"
    assert "Markdown" in error["message"]


def test_provider_timeout_persists_partial_content_with_clear_interrupted_state(monkeypatch):
    auth = analysis_auth("timeout-stream")
    monkeypatch.setattr(session_service, "_redis", FailingRedis())
    session_service._memory_histories.clear()
    session_service._memory_sessions.clear()
    monkeypatch.setattr(chat_routes, "_recall_memory_context", lambda *_args: [])
    monkeypatch.setattr(chat_routes, "_store_memory_candidate", lambda *_args: None)

    def timeout_stream(*_args, **_kwargs):
        yield "Partial answer."
        raise TimeoutError("provider timed out")

    monkeypatch.setattr(chat_routes, "stream_answer", timeout_stream)
    app.dependency_overrides[require_normal_user] = lambda: auth
    session_id = f"timeout-stream-{uuid.uuid4().hex}"

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/chat/stream",
                json={"question": "Explain the report", "session_id": session_id},
            )
    finally:
        app.dependency_overrides.pop(require_normal_user, None)

    payloads = _sse_json_payloads(response.text)
    error = next(payload for payload in payloads if payload.get("type") == "error")
    history = session_service.get_history(session_id, auth.user.user_id)
    assert not any(payload.get("type") == "done" for payload in payloads)
    assert error["finish_reason"] == "timeout"
    assert error["completion_status"] == "interrupted"
    assert error["content"] == history[-1]["content"]
    assert history[-1]["content"].startswith("Partial answer.")
    assert history[-1]["content"].endswith(session_service.INTERRUPTED_MESSAGE)


def _sse_json_payloads(response_text: str) -> list[dict]:
    payloads = []
    for block in response_text.split("\n\n"):
        if not block.startswith("data: "):
            continue
        data = block[6:]
        if data == "[DONE]":
            continue
        payloads.append(json.loads(data))
    return payloads


def analysis_auth(name: str) -> AuthContext:
    return AuthContext(
        token=f"token-{name}",
        user=UserIdentity(
            user_id=f"owner-{name}",
            email=f"{name}@example.com",
            is_admin=False,
            account_type="user",
        ),
    )


def login_payload(username: str, password: str) -> dict:
    email = email_for(username)
    try:
        register_user(email, password)
    except Exception:
        pass
    return {"email": email, "password": password}


def email_for(username: str) -> str:
    if "@" in username:
        return username
    return f"{username}@example.com"


def login_headers(client: TestClient, monkeypatch, username: str, password: str):
    _ = monkeypatch

    login_response = client.post(
        "/api/auth/login",
        json=login_payload(username, password),
    )
    token = login_response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}
