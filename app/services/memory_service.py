import hashlib
import json
import re
from typing import Protocol

import redis

from app.core.config import settings
from app.schemas.memory import MemoryItem, MemoryRecallResult

_redis = redis.from_url(
    settings.REDIS_URL,
    decode_responses=True,
    socket_connect_timeout=1,
    socket_timeout=1,
)
_memory_store: dict[str, list[dict]] = {}
_TOKEN_PATTERN = re.compile(r"[a-z0-9]{3,}")
_REMEMBER_PATTERN = re.compile(
    r"\bremember(?:\s+that)?\s+(?P<memory>.+)",
    flags=re.IGNORECASE | re.DOTALL,
)
_MEMORY_KEYWORDS = (
    "my company",
    "our company",
    "my base currency",
    "our base currency",
    "my fiscal year",
    "our fiscal year",
    "i prefer",
    "we prefer",
)


class MemoryBackend(Protocol):
    name: str

    def add(self, user_id: str, content: str, source: str = "chat") -> MemoryItem:
        ...

    def search(self, user_id: str, query: str, limit: int) -> list[MemoryItem]:
        ...


class LocalMemoryBackend:
    name = "local"

    def add(self, user_id: str, content: str, source: str = "chat") -> MemoryItem:
        item = _memory_item(content, source)
        entries = _load_entries(user_id)
        entries = [
            entry
            for entry in entries
            if entry.get("content", "").casefold() != item.content.casefold()
        ]
        entries.insert(0, item.model_dump())
        entries = entries[: settings.MEMORY_MAX_ITEMS]
        _save_entries(user_id, entries)
        return item

    def search(self, user_id: str, query: str, limit: int) -> list[MemoryItem]:
        query_tokens = _tokens(query)
        if not query_tokens:
            return []

        ranked = []
        for entry in _load_entries(user_id):
            content = entry.get("content", "")
            memory_tokens = _tokens(content)
            if not memory_tokens:
                continue
            overlap = len(query_tokens & memory_tokens)
            if overlap == 0:
                continue
            ranked.append((overlap / len(query_tokens), entry))

        ranked.sort(key=lambda item: item[0], reverse=True)
        return [
            MemoryItem.model_validate({**entry, "score": score})
            for score, entry in ranked[:limit]
        ]


def add_memory(user_id: str, content: str, source: str = "chat") -> MemoryItem | None:
    normalized = _normalize_content(content)
    if not normalized:
        return None
    return _backend().add(user_id, normalized, source)


def delete_user_memories(user_id: str) -> None:
    key = _memory_key(user_id)
    redis_error = None
    try:
        _redis.delete(key)
    except redis.RedisError as exc:
        redis_error = exc

    _memory_store.pop(key, None)

    if redis_error is not None:
        raise redis_error


def recall_memories(user_id: str, query: str, limit: int | None = None) -> MemoryRecallResult:
    try:
        backend = _backend()
        recall_limit = limit or settings.MEMORY_RECALL_LIMIT
        memories = backend.search(user_id, query, recall_limit)
        return MemoryRecallResult(memories=memories, backend=backend.name)
    except Exception as exc:
        return MemoryRecallResult(
            memories=[],
            backend="local",
            failed=True,
            error_message=str(exc),
        )


def extract_memory_candidate(question: str, answer: str = "") -> str | None:
    text = question.strip()
    match = _REMEMBER_PATTERN.search(text)
    if match:
        return _normalize_content(match.group("memory"))

    lowered = text.casefold()
    if any(keyword in lowered for keyword in _MEMORY_KEYWORDS):
        return _normalize_content(text)

    return None


def format_memory_context(memories: list[MemoryItem]) -> list[str]:
    return [memory.content for memory in memories if memory.content.strip()]


def _backend() -> MemoryBackend:
    return LocalMemoryBackend()


def _memory_key(user_id: str) -> str:
    return f"user:{user_id}:memories"


def _load_entries(user_id: str) -> list[dict]:
    key = _memory_key(user_id)
    try:
        raw = _redis.get(key)
    except redis.RedisError:
        return list(_memory_store.get(key, []))

    if not raw:
        return []
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return []
    return payload if isinstance(payload, list) else []


def _save_entries(user_id: str, entries: list[dict]) -> None:
    key = _memory_key(user_id)
    try:
        _redis.set(key, json.dumps(entries))
    except redis.RedisError:
        _memory_store[key] = list(entries)


def _memory_item(content: str, source: str) -> MemoryItem:
    return MemoryItem(
        memory_id=_memory_id(content),
        content=content,
        source=source,
    )


def _memory_id(content: str) -> str:
    digest = hashlib.sha256(content.casefold().encode("utf-8")).hexdigest()[:16]
    return f"mem-{digest}"


def _normalize_content(content: str) -> str:
    normalized = " ".join(content.strip().split())
    return normalized[:500]


def _tokens(value: str) -> set[str]:
    return set(_TOKEN_PATTERN.findall(value.casefold()))
