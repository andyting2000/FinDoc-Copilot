import hashlib
import math
import re

from typing import List

from app.embeddings.hf_inference_client import HFInferenceEmbeddingClient
from app.core.config import settings

_client = None

TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def embed_text(text: str) -> List[float]:
    if settings.E2E_TEST_MODE:
        return _deterministic_test_embedding(text)

    return _embedding_client().embed_texts([text])[0]


def detect_embedding_dimension(text: str = "FinDoc embedding dimension probe") -> int:
    return len(embed_text(text))


def embed_batch(texts: List[str]) -> List[List[float]]:
    if settings.E2E_TEST_MODE:
        return [_deterministic_test_embedding(text) for text in texts]

    return _embedding_client().embed_texts(texts)


def _embedding_client():
    global _client
    if _client is None:
        _client = HFInferenceEmbeddingClient(
            model_id=settings.embedding_model_id,
            api_key=settings.hf_token,
            provider=settings.EMBEDDING_PROVIDER,
            api_base=settings.EMBEDDING_API_BASE,
            timeout=settings.EMBEDDING_TIMEOUT_SECONDS,
            truncate=settings.EMBEDDING_TRUNCATE,
            batch_size=settings.EMBEDDING_BATCH_SIZE,
        )
    return _client


def _deterministic_test_embedding(text: str) -> List[float]:
    dimension = int(settings.embedding_dimension)
    vector = [0.0] * dimension
    tokens = TOKEN_RE.findall(text.casefold())
    if not tokens:
        vector[0] = 1.0
        return vector

    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
        index = int(digest[:8], 16) % dimension
        vector[index] += 1.0

    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]
