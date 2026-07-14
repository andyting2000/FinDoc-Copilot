import json
import time
import redis
from app.core.config import settings

_redis = redis.from_url(
    settings.REDIS_URL,
    decode_responses=True,
    socket_connect_timeout=1,
    socket_timeout=1,
)
SESSION_TTL_SECONDS = 60 * 60 * 24  # 24 hours
SESSION_STATUS_IDLE = "idle"
SESSION_STATUS_GENERATING = "generating"
SESSION_STATUS_INTERRUPTED = "interrupted"
INTERRUPTED_MESSAGE = "Response interrupted. Please ask again."
_memory_histories: dict[str, tuple[float, list[dict]]] = {}
_memory_sessions: dict[str, tuple[float, dict]] = {}


def _key(session_id: str, user_id: str) -> str:
    return f"user:{user_id}:session:{session_id}"


def get_history(session_id: str, user_id: str) -> list[dict]:
    key = _key(session_id, user_id)
    try:
        raw = _redis.get(key)
    except redis.RedisError:
        return _get_memory_history(key)

    if not raw:
        return []
    try:
        return _payload_to_history(json.loads(raw))
    except json.JSONDecodeError:
        return []


def append_messages(
    session_id: str,
    user_id: str,
    new_messages: list[dict],
    document_id: str = "",
    document_name: str = "",
    status: str = SESSION_STATUS_IDLE,
):
    key = _key(session_id, user_id)
    payload = _get_session_payload(session_id, user_id)
    history = list(payload["messages"])
    history.extend(new_messages)
    payload["messages"] = history
    _save_session_payload(key, payload, document_id, document_name, status)


def start_generation(
    session_id: str,
    user_id: str,
    question: str,
    document_id: str = "",
    document_name: str = "",
) -> None:
    append_messages(
        session_id,
        user_id,
        [{"role": "user", "content": question}],
        document_id,
        document_name,
        status=SESSION_STATUS_GENERATING,
    )


def finish_generation(
    session_id: str,
    user_id: str,
    answer: str,
    document_id: str = "",
    document_name: str = "",
) -> str:
    append_messages(
        session_id,
        user_id,
        [{"role": "assistant", "content": answer}],
        document_id,
        document_name,
        status=SESSION_STATUS_IDLE,
    )
    return answer


def mark_generation_interrupted(
    session_id: str,
    user_id: str,
    partial_answer: str = "",
    document_id: str = "",
    document_name: str = "",
) -> str:
    key = _key(session_id, user_id)
    payload = _get_session_payload(session_id, user_id)
    history = list(payload["messages"])
    notice = INTERRUPTED_MESSAGE
    content = partial_answer.strip()
    if content:
        content = f"{content}\n\n{notice}"
    else:
        content = notice

    if not history or history[-1].get("role") != "assistant":
        history.append({"role": "assistant", "content": content})
    else:
        existing = str(history[-1].get("content") or "").strip()
        content = (
            existing
            if existing.endswith(INTERRUPTED_MESSAGE)
            else f"{existing}\n\n{INTERRUPTED_MESSAGE}"
            if existing
            else INTERRUPTED_MESSAGE
        )
        history[-1] = {**history[-1], "content": content}
    payload["messages"] = history
    _save_session_payload(
        key,
        payload,
        document_id,
        document_name,
        SESSION_STATUS_INTERRUPTED,
    )
    return content


def list_sessions(user_id: str) -> list[dict]:
    pattern = _key("*", user_id)
    try:
        keys = list(_redis.scan_iter(match=pattern))
        payloads = []
        for key in keys:
            raw = _redis.get(key)
            if not raw:
                continue
            session_id = key.rsplit(":session:", 1)[-1]
            try:
                payload = _normalize_payload(json.loads(raw))
            except json.JSONDecodeError:
                continue
            payloads.append(_payload_to_summary(session_id, payload))
        return sorted(payloads, key=lambda item: item["updated_at"] or 0, reverse=True)
    except redis.RedisError:
        return _list_memory_sessions(user_id)


def count_user_sessions(user_id: str) -> int:
    return len(list_sessions(user_id))


def clear_history(session_id: str, user_id: str):
    key = _key(session_id, user_id)
    try:
        _redis.delete(key)
    except redis.RedisError:
        pass
    _memory_histories.pop(key, None)
    _memory_sessions.pop(key, None)


def clear_user_sessions(user_id: str):
    pattern = _key("*", user_id)
    redis_error = None
    try:
        keys = list(_redis.scan_iter(match=pattern))
        if keys:
            _redis.delete(*keys)
    except redis.RedisError as exc:
        redis_error = exc

    prefix = _key("", user_id)
    for key in list(_memory_histories.keys()):
        if key.startswith(prefix):
            _memory_histories.pop(key, None)
    for key in list(_memory_sessions.keys()):
        if key.startswith(prefix):
            _memory_sessions.pop(key, None)

    if redis_error is not None:
        raise redis_error


def _save_session_payload(
    key: str,
    payload: dict,
    document_id: str = "",
    document_name: str = "",
    status: str = SESSION_STATUS_IDLE,
) -> None:
    if document_id:
        payload["document_id"] = document_id
    if document_name:
        payload["documentName"] = document_name
    payload["status"] = _normalize_status(status)
    payload["updated_at"] = time.time()
    try:
        _redis.set(key, json.dumps(payload), ex=SESSION_TTL_SECONDS)
    except redis.RedisError:
        expires_at = time.time() + SESSION_TTL_SECONDS
        _memory_sessions[key] = (expires_at, payload)
        _memory_histories[key] = (expires_at, list(payload.get("messages", [])))


def _get_memory_history(key: str) -> list[dict]:
    payload_entry = _memory_sessions.get(key)
    if payload_entry:
        expires_at, payload = payload_entry
        if expires_at < time.time():
            _memory_sessions.pop(key, None)
            _memory_histories.pop(key, None)
            return []
        return list(payload.get("messages", []))

    entry = _memory_histories.get(key)
    if not entry:
        return []

    expires_at, history = entry
    if expires_at < time.time():
        _memory_histories.pop(key, None)
        return []
    return list(history)


def _get_session_payload(session_id: str, user_id: str) -> dict:
    key = _key(session_id, user_id)
    try:
        raw = _redis.get(key)
    except redis.RedisError:
        entry = _memory_sessions.get(key)
        if entry:
            expires_at, payload = entry
            if expires_at >= time.time():
                return _normalize_payload(payload)
        return {"messages": _get_memory_history(key)}

    if not raw:
        return {"messages": []}
    try:
        return _normalize_payload(json.loads(raw))
    except json.JSONDecodeError:
        return {"messages": []}


def _payload_to_history(payload) -> list[dict]:
    return _normalize_payload(payload)["messages"]


def _normalize_payload(payload) -> dict:
    if isinstance(payload, list):
        return {"messages": payload}
    if isinstance(payload, dict):
        messages = payload.get("messages")
        if not isinstance(messages, list):
            messages = []
        return {
            "messages": messages,
            "document_id": payload.get("document_id") or "",
            "documentName": payload.get("documentName") or "",
            "status": _normalize_status(payload.get("status")),
            "updated_at": payload.get("updated_at"),
        }
    return {"messages": []}


def _normalize_status(status) -> str:
    if status in {
        SESSION_STATUS_IDLE,
        SESSION_STATUS_GENERATING,
        SESSION_STATUS_INTERRUPTED,
    }:
        return status
    return SESSION_STATUS_IDLE


def _payload_to_summary(session_id: str, payload: dict) -> dict:
    messages = payload["messages"]
    first_user_message = next(
        (
            message.get("content", "")
            for message in messages
            if message.get("role") == "user" and message.get("content")
        ),
        "New chat",
    )
    return {
        "id": session_id,
        "title": first_user_message[:48],
        "document_id": payload.get("document_id") or "",
        "documentName": payload.get("documentName") or "",
        "message_count": len(messages),
        "status": payload.get("status") or SESSION_STATUS_IDLE,
        "updated_at": payload.get("updated_at"),
    }


def _list_memory_sessions(user_id: str) -> list[dict]:
    prefix = _key("", user_id)
    summaries = []
    for key, (expires_at, payload) in list(_memory_sessions.items()):
        if expires_at < time.time():
            _memory_sessions.pop(key, None)
            continue
        if not key.startswith(prefix):
            continue
        session_id = key.rsplit(":session:", 1)[-1]
        summaries.append(_payload_to_summary(session_id, _normalize_payload(payload)))
    return sorted(summaries, key=lambda item: item["updated_at"] or 0, reverse=True)
