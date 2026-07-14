from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from app.api.routes import chat as chat_routes
from app.core.config import settings
from app.db import vector_store
from app.main import app
from app.services import embedding_service, llm_service
from app.services.auth_service import register_user


def test_embedding_call_success_and_dimension_detection(monkeypatch):
    class FakeEmbeddingClient:
        def embed_texts(self, texts):
            assert texts
            return [[0.01] * settings.embedding_dimension for _text in texts]

    monkeypatch.setattr(embedding_service, "_client", FakeEmbeddingClient())

    vector = embedding_service.embed_text("Revenue was $10 million.")

    assert len(vector) == settings.embedding_dimension
    assert embedding_service.detect_embedding_dimension() == settings.embedding_dimension


def test_e2e_test_mode_uses_deterministic_local_embedding(monkeypatch):
    monkeypatch.setattr(settings, "E2E_TEST_MODE", True)

    vector = embedding_service.embed_text("Total assets were $42 million.")

    assert len(vector) == settings.embedding_dimension
    assert vector == embedding_service.embed_text("Total assets were $42 million.")
    assert any(value for value in vector)


def test_vector_schema_uses_configured_embedding_dimension(monkeypatch):
    executed_sql = []

    class FakeCursor:
        def execute(self, sql, params=None):
            executed_sql.append(str(sql))

        def fetchone(self):
            return [settings.embedding_dimension]

    class FakeConnection:
        def cursor(self):
            return FakeCursor()

        def commit(self):
            pass

    monkeypatch.setattr(vector_store, "get_conn", lambda: FakeConnection())
    monkeypatch.setattr(vector_store, "release_conn", lambda _conn: None)

    vector_store.create_table()

    assert any(
        f"embedding    vector({settings.embedding_dimension})" in sql
        for sql in executed_sql
    )


def test_vector_schema_requires_reindex_when_existing_dimension_has_rows(monkeypatch):
    fetch_results = iter([[768], [1]])

    class FakeCursor:
        def execute(self, _sql, params=None):
            pass

        def fetchone(self):
            return next(fetch_results)

    class FakeConnection:
        def cursor(self):
            return FakeCursor()

        def commit(self):
            pass

    monkeypatch.setattr(vector_store, "get_conn", lambda: FakeConnection())
    monkeypatch.setattr(vector_store, "release_conn", lambda _conn: None)

    with pytest.raises(RuntimeError, match="Delete and reindex stored embeddings"):
        vector_store.create_table()


def test_vector_store_rejects_wrong_embedding_dimension():
    with pytest.raises(ValueError, match="Embedding dimension mismatch"):
        vector_store._validate_embedding_dimension([0.01] * 768)


def test_chat_completion_success_with_configured_model(monkeypatch):
    class FakeLLMClient:
        def chat_completion(self, model, messages, stream, max_tokens, temperature):
            assert model == settings.LLM_MODEL
            assert stream is False
            assert messages
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(message=SimpleNamespace(content='{"status": "ok"}'))
                ]
            )

    monkeypatch.setattr(llm_service, "_client", FakeLLMClient())

    raw = llm_service.extract_financial_json(
        ["Revenue was $10 million."],
        "extract revenue",
    )

    assert raw == '{"status": "ok"}'


def test_e2e_test_mode_streams_deterministic_chat_answer(monkeypatch):
    monkeypatch.setattr(settings, "E2E_TEST_MODE", True)

    answer = "".join(
        llm_service.stream_answer(
            ["Total assets were $42 million."],
            "What are the total assets?",
        )
    )

    assert answer == "From the retrieved sections, total assets were $42 million."


def test_legacy_extraction_json_parse_path_accepts_fenced_json(monkeypatch):
    email = "model-compat-user@example.com"
    try:
        register_user(email, "model-compat-password")
    except Exception:
        pass
    monkeypatch.setattr(chat_routes, "retrieve_context", lambda *_args, **_kwargs: ["context"])
    monkeypatch.setattr(
        chat_routes,
        "extract_financial_json",
        lambda *_args, **_kwargs: '```json\n{"revenue": "1,000", "currency": "USD"}\n```',
    )

    with TestClient(app) as client:
        login = client.post(
            "/api/auth/login",
            json={"email": email, "password": "model-compat-password"},
        )
        token = login.json()["access_token"]
        response = client.post(
            "/api/chat/extract",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "instruction": "extract revenue",
                "filename": "report.pdf",
                "document_id": "11111111-1111-1111-1111-111111111111",
            },
        )

    assert response.status_code == 200
    assert response.json() == {"revenue": "1000", "currency": "USD"}
