import pytest

from app.embeddings.hf_inference_client import (
    EmbeddingProviderError,
    HFInferenceEmbeddingClient,
)


class FakeResponse:
    def __init__(self, status_code: int, text: str = "temporary"):
        self.status_code = status_code
        self.text = text


class FakeHTTPError(RuntimeError):
    def __init__(self, status_code: int):
        super().__init__("provider failed")
        self.response = FakeResponse(status_code)


def test_hf_embedding_client_batches_and_returns_vectors():
    calls = []

    class FakeClient:
        def __init__(self, **kwargs):
            calls.append(("init", kwargs))

        def feature_extraction(self, text, model, truncate):
            calls.append(("embed", text, model, truncate))
            return [[float(len(text)), 0.5]]

    client = HFInferenceEmbeddingClient(
        model_id="Qwen/Qwen3-Embedding-8B",
        api_key="secret-token",
        provider="hf_inference",
        batch_size=2,
        client_factory=FakeClient,
    )

    vectors = client.embed_texts(["revenue", "", "assets"])

    assert vectors == [[7.0, 0.5], [1.0, 0.5], [6.0, 0.5]]
    assert calls[0][1]["provider"] == "hf-inference"
    assert calls[1:] == [
        ("embed", "revenue", "Qwen/Qwen3-Embedding-8B", True),
        ("embed", " ", "Qwen/Qwen3-Embedding-8B", True),
        ("embed", "assets", "Qwen/Qwen3-Embedding-8B", True),
    ]


def test_hf_embedding_client_retries_transient_statuses(monkeypatch):
    monkeypatch.setattr("app.embeddings.hf_inference_client.time.sleep", lambda _delay: None)
    attempts = []

    class FakeClient:
        def __init__(self, **_kwargs):
            pass

        def feature_extraction(self, text, model, truncate):
            attempts.append(text)
            if len(attempts) < 3:
                raise FakeHTTPError(429)
            return [[1.0, 2.0]]

    client = HFInferenceEmbeddingClient(
        model_id="Qwen/Qwen3-Embedding-8B",
        api_key="secret-token",
        max_retries=3,
        client_factory=FakeClient,
    )

    assert client.embed_texts(["revenue"]) == [[1.0, 2.0]]
    assert attempts == ["revenue", "revenue", "revenue"]


def test_hf_embedding_client_error_includes_context_without_token(monkeypatch):
    monkeypatch.setattr("app.embeddings.hf_inference_client.time.sleep", lambda _delay: None)

    class FakeClient:
        def __init__(self, **_kwargs):
            pass

        def feature_extraction(self, text, model, truncate):
            raise FakeHTTPError(503)

    client = HFInferenceEmbeddingClient(
        model_id="Qwen/Qwen3-Embedding-8B",
        api_key="secret-token",
        max_retries=0,
        client_factory=FakeClient,
    )

    with pytest.raises(EmbeddingProviderError) as exc_info:
        client.embed_texts(["revenue"])

    message = str(exc_info.value)
    assert "batch_index=0" in message
    assert "model_id=Qwen/Qwen3-Embedding-8B" in message
    assert "status=503" in message
    assert "secret-token" not in message


def test_hf_embedding_client_rejects_none_input():
    class FakeClient:
        def __init__(self, **_kwargs):
            pass

    client = HFInferenceEmbeddingClient(
        model_id="Qwen/Qwen3-Embedding-8B",
        api_key="secret-token",
        client_factory=FakeClient,
    )

    with pytest.raises(ValueError, match="batch_index=0"):
        client.embed_texts([None])
