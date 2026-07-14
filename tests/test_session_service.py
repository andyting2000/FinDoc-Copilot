import json

import app.services.session_service as session_service


class FakeRedis:
    def __init__(self):
        self.store = {}
        self.expirations = {}
        self.deleted = []

    def get(self, key):
        return self.store.get(key)

    def set(self, key, value, ex=None):
        self.store[key] = value
        self.expirations[key] = ex

    def delete(self, key):
        self.deleted.append(key)
        self.store.pop(key, None)

    def scan_iter(self, match=None):
        if match is None:
            yield from self.store.keys()
            return

        prefix, _, suffix = match.partition("*")
        for key in list(self.store.keys()):
            if key.startswith(prefix) and key.endswith(suffix):
                yield key


def test_redis_session_storage_and_retrieval(monkeypatch):
    fake_redis = FakeRedis()
    monkeypatch.setattr(session_service, "_redis", fake_redis)

    session_service.append_messages(
        "session-1",
        "user-a",
        [
            {"role": "user", "content": "What is revenue?"},
            {"role": "assistant", "content": "Revenue was $10."},
        ],
        "doc-1",
        "report.pdf",
    )

    assert session_service.get_history("session-1", "user-a") == [
        {"role": "user", "content": "What is revenue?"},
        {"role": "assistant", "content": "Revenue was $10."},
    ]
    payload = json.loads(fake_redis.store["user:user-a:session:session-1"])
    assert payload["document_id"] == "doc-1"
    assert payload["documentName"] == "report.pdf"
    assert payload["status"] == "idle"
    assert fake_redis.expirations["user:user-a:session:session-1"] == (
        session_service.SESSION_TTL_SECONDS
    )


def test_redis_session_listing_is_user_scoped_and_sorted(monkeypatch):
    fake_redis = FakeRedis()
    monkeypatch.setattr(session_service, "_redis", fake_redis)
    fake_redis.store["user:user-a:session:older"] = json.dumps(
        {
            "messages": [{"role": "user", "content": "Older question"}],
            "updated_at": 10,
        }
    )
    fake_redis.store["user:user-a:session:newer"] = json.dumps(
        {
            "messages": [{"role": "user", "content": "Newer question"}],
            "updated_at": 20,
        }
    )
    fake_redis.store["user:user-b:session:hidden"] = json.dumps(
        {
            "messages": [{"role": "user", "content": "Other user question"}],
            "updated_at": 30,
        }
    )

    sessions = session_service.list_sessions("user-a")

    assert [session["id"] for session in sessions] == ["newer", "older"]
    assert [session["title"] for session in sessions] == [
        "Newer question",
        "Older question",
    ]
    assert session_service.count_user_sessions("user-a") == 2


def test_generation_lifecycle_persists_pending_user_message(monkeypatch):
    fake_redis = FakeRedis()
    monkeypatch.setattr(session_service, "_redis", fake_redis)

    session_service.start_generation(
        "session-pending",
        "user-a",
        "Pending question",
        "doc-1",
        "report.pdf",
    )

    assert session_service.get_history("session-pending", "user-a") == [
        {"role": "user", "content": "Pending question"},
    ]
    sessions = session_service.list_sessions("user-a")
    assert sessions[0]["id"] == "session-pending"
    assert sessions[0]["status"] == "generating"
    assert sessions[0]["title"] == "Pending question"
    assert sessions[0]["document_id"] == "doc-1"
    assert sessions[0]["documentName"] == "report.pdf"

    session_service.finish_generation(
        "session-pending",
        "user-a",
        "Completed answer.",
        "doc-1",
        "report.pdf",
    )

    assert session_service.get_history("session-pending", "user-a") == [
        {"role": "user", "content": "Pending question"},
        {"role": "assistant", "content": "Completed answer."},
    ]
    assert session_service.list_sessions("user-a")[0]["status"] == "idle"


def test_generation_interruption_preserves_session_and_user_message(monkeypatch):
    fake_redis = FakeRedis()
    monkeypatch.setattr(session_service, "_redis", fake_redis)

    session_service.start_generation("session-interrupted", "user-a", "Question")
    session_service.mark_generation_interrupted("session-interrupted", "user-a")

    assert session_service.get_history("session-interrupted", "user-a") == [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": session_service.INTERRUPTED_MESSAGE},
    ]
    assert session_service.list_sessions("user-a")[0]["status"] == "interrupted"


def test_redis_session_delete_removes_only_user_scoped_key(monkeypatch):
    fake_redis = FakeRedis()
    monkeypatch.setattr(session_service, "_redis", fake_redis)
    fake_redis.store["user:user-a:session:shared"] = json.dumps(
        {"messages": [{"role": "user", "content": "Delete me"}]}
    )
    fake_redis.store["user:user-b:session:shared"] = json.dumps(
        {"messages": [{"role": "user", "content": "Keep me"}]}
    )

    session_service.clear_history("shared", "user-a")

    assert "user:user-a:session:shared" not in fake_redis.store
    assert "user:user-b:session:shared" in fake_redis.store
    assert fake_redis.deleted == ["user:user-a:session:shared"]
    assert session_service.get_history("shared", "user-a") == []
    assert session_service.get_history("shared", "user-b") == [
        {"role": "user", "content": "Keep me"}
    ]
