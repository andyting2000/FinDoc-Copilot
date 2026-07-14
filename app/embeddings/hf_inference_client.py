import time
from typing import Callable, Protocol

import numpy as np
from huggingface_hub import InferenceClient

from app.services.hf_errors import format_hf_error


class EmbeddingClient(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...


class EmbeddingProviderError(RuntimeError):
    pass


class HFInferenceEmbeddingClient:
    def __init__(
        self,
        model_id: str,
        api_key: str,
        provider: str = "hf_inference",
        api_base: str | None = None,
        timeout: int = 60,
        truncate: bool = True,
        batch_size: int = 8,
        max_retries: int = 3,
        retry_base_delay: float = 0.5,
        client_factory: Callable[..., InferenceClient] = InferenceClient,
    ):
        if not model_id:
            raise ValueError("Embedding model id is required.")
        if not api_key:
            raise ValueError("HF token is required for remote embeddings.")
        self.model_id = model_id
        self.truncate = truncate
        self.batch_size = max(1, int(batch_size))
        self.max_retries = max(0, int(max_retries))
        self.retry_base_delay = max(0.0, retry_base_delay)
        provider_name = _normalized_provider(provider)
        client_kwargs = {
            "model": model_id,
            "provider": provider_name,
            "api_key": api_key,
            "timeout": timeout,
        }
        if api_base and api_base != "https://api-inference.huggingface.co":
            client_kwargs["base_url"] = api_base
        self._client = client_factory(**client_kwargs)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        normalized = [_normalize_text(text, index) for index, text in enumerate(texts)]
        embeddings: list[list[float]] = []
        for batch_start in range(0, len(normalized), self.batch_size):
            batch = normalized[batch_start:batch_start + self.batch_size]
            for offset, text in enumerate(batch):
                embeddings.append(
                    self._embed_one(text=text, batch_index=batch_start + offset)
                )
        return embeddings

    def _embed_one(self, text: str, batch_index: int) -> list[float]:
        for attempt in range(self.max_retries + 1):
            try:
                result = self._client.feature_extraction(
                    text,
                    model=self.model_id,
                    truncate=self.truncate,
                )
                return np.array(result).flatten().tolist()
            except Exception as exc:
                status_code = _status_code(exc)
                should_retry = status_code in {429} or (
                    status_code is not None and 500 <= status_code <= 599
                )
                if should_retry and attempt < self.max_retries:
                    time.sleep(self.retry_base_delay * (2 ** attempt))
                    continue
                status_part = f" status={status_code}" if status_code is not None else ""
                raise EmbeddingProviderError(
                    f"HF embedding failed for batch_index={batch_index} "
                    f"model_id={self.model_id}{status_part}: {format_hf_error(exc)}"
                ) from exc


def _normalized_provider(provider: str) -> str:
    normalized = (provider or "hf_inference").strip().lower().replace("_", "-")
    return "hf-inference" if normalized == "hf-inference" else normalized


def _normalize_text(text: str, index: int) -> str:
    if text is None:
        raise ValueError(f"Embedding text at batch_index={index} is None.")
    normalized = str(text).strip()
    return normalized if normalized else " "


def _status_code(exc: Exception) -> int | None:
    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None) if response is not None else None
    return int(status_code) if status_code is not None else None
