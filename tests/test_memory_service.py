import json

import redis

import app.services.memory_service as memory_service


class FakeRedis:
    def __init__(self):
        self.store = {}

    def get(self, key):
        return self.store.get(key)

    def set(self, key, value):
        self.store[key] = value


class FailingRedis:
    def get(self, *_args, **_kwargs):
        raise redis.RedisError("redis unavailable")

    def set(self, *_args, **_kwargs):
        raise redis.RedisError("redis unavailable")


def test_memory_write_and_recall(monkeypatch):
    fake_redis = FakeRedis()
    monkeypatch.setattr(memory_service, "_redis", fake_redis)

    stored = memory_service.add_memory(
        "user-a",
        "Remember that my base currency is SGD.",
    )
    result = memory_service.recall_memories("user-a", "What is my base currency?")

    assert stored is not None
    assert result.failed is False
    assert result.backend == "local"
    assert [memory.content for memory in result.memories] == [
        "Remember that my base currency is SGD."
    ]
    payload = json.loads(fake_redis.store["user:user-a:memories"])
    assert payload[0]["memory_id"] == stored.memory_id


def test_memory_recall_is_user_scoped(monkeypatch):
    fake_redis = FakeRedis()
    monkeypatch.setattr(memory_service, "_redis", fake_redis)

    memory_service.add_memory("user-a", "My fiscal year ends in March.")
    memory_service.add_memory("user-b", "My fiscal year ends in December.")

    result = memory_service.recall_memories("user-a", "When does my fiscal year end?")

    assert [memory.content for memory in result.memories] == [
        "My fiscal year ends in March."
    ]


def test_memory_uses_in_process_fallback_when_redis_fails(monkeypatch):
    monkeypatch.setattr(memory_service, "_redis", FailingRedis())
    memory_service._memory_store.clear()

    memory_service.add_memory("user-a", "I prefer concise answers.")
    result = memory_service.recall_memories("user-a", "Do I prefer concise responses?")

    assert result.failed is False
    assert [memory.content for memory in result.memories] == [
        "I prefer concise answers."
    ]


def test_memory_lookup_failure_returns_empty_failed_result(monkeypatch):
    class BrokenBackend:
        name = "broken"

        def search(self, *_args, **_kwargs):
            raise RuntimeError("memory backend down")

    monkeypatch.setattr(memory_service, "_backend", lambda: BrokenBackend())

    result = memory_service.recall_memories("user-a", "What should you remember?")

    assert result.failed is True
    assert result.memories == []
    assert result.error_message == "memory backend down"


def test_memory_candidate_extraction_is_conservative():
    assert (
        memory_service.extract_memory_candidate(
            "Remember that my company reports in SGD."
        )
        == "my company reports in SGD."
    )
    assert memory_service.extract_memory_candidate("What is revenue?") is None
