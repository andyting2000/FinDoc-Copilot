import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass

import redis
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import settings
from app.db.user_store import (
    create_user,
    delete_user_by_user_id,
    get_user_by_user_id,
    get_user_by_username,
    update_user_password_hash,
)
from app.schemas.auth import UserIdentity, normalize_email_value, validate_email_like

_redis = redis.from_url(
    settings.REDIS_URL,
    decode_responses=True,
    socket_connect_timeout=1,
    socket_timeout=1,
)
_bearer = HTTPBearer(auto_error=False)
_memory_sessions: dict[str, tuple[float, UserIdentity]] = {}
_revoked_user_ids: set[str] = set()


@dataclass(frozen=True)
class AuthContext:
    token: str
    user: UserIdentity


class UsernameAlreadyExistsError(ValueError):
    pass


class AccountDeletionError(RuntimeError):
    pass


class PasswordChangeError(RuntimeError):
    pass


def normalize_email(email: str) -> str:
    return validate_email_like(email)


def normalize_username(username: str) -> str:
    return normalize_email_value(username)


def user_id_for_email(email: str) -> str:
    normalized = normalize_email(email)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def user_id_for_username(username: str) -> str:
    return user_id_for_email(username)


def admin_email() -> str:
    return normalize_email(settings.AUTH_ADMIN_EMAIL)


def admin_user_id() -> str:
    digest = hashlib.sha256(admin_email().encode("utf-8")).hexdigest()[:16]
    return f"admin-{digest}"


def is_bootstrap_admin_email(email: str) -> bool:
    try:
        normalized = normalize_email(email)
    except ValueError:
        return False
    return hmac.compare_digest(normalized, admin_email())


def is_bootstrap_admin_user_id(user_id: str) -> bool:
    return hmac.compare_digest(user_id, admin_user_id())


def verify_credentials(email: str, password: str) -> UserIdentity | None:
    try:
        normalized_email = normalize_email(email)
    except ValueError:
        return None

    if hmac.compare_digest(normalized_email, admin_email()):
        if _verify_admin_password(password):
            return UserIdentity(
                user_id=admin_user_id(),
                email=normalized_email,
                is_admin=True,
                account_type="admin",
            )
        return None

    try:
        stored_user = get_user_by_username(normalized_email)
    except Exception:
        stored_user = None

    if stored_user is not None and verify_password_hash(
        password, stored_user["password_hash"]
    ):
        return _stored_user_identity(stored_user)
    return None


def verify_user_password(user: UserIdentity, password: str) -> bool:
    if user.is_admin or user.account_type == "admin":
        return _verify_admin_password(password) if is_bootstrap_admin_user_id(user.user_id) else False

    stored_user = get_user_by_user_id(user.user_id)
    if stored_user is None:
        return False
    if not hmac.compare_digest(stored_user["username"], normalize_email_value(user.email)):
        return False
    return verify_password_hash(password, stored_user["password_hash"])


def is_registered_user(user: UserIdentity) -> bool:
    if user.is_admin or user.account_type == "admin":
        return False

    stored_user = get_user_by_user_id(user.user_id)
    return (
        stored_user is not None
        and hmac.compare_digest(stored_user["username"], normalize_email_value(user.email))
    )


def delete_user_auth_record(user: UserIdentity) -> None:
    if user.is_admin or user.account_type == "admin":
        raise AccountDeletionError("Only registered user accounts can be deleted.")
    deleted = delete_user_by_user_id(user.user_id)
    if not deleted:
        raise AccountDeletionError("Only registered user accounts can be deleted.")


def change_user_password(
    user: UserIdentity,
    current_password: str,
    new_password: str,
) -> None:
    if not is_registered_user(user):
        raise PasswordChangeError("Only registered user accounts can change password.")
    if not verify_user_password(user, current_password):
        raise PasswordChangeError("Current password is incorrect.")

    updated = update_user_password_hash(
        user_id=user.user_id,
        password_hash=create_password_hash(new_password),
    )
    if not updated:
        raise PasswordChangeError("Password change failed.")


def register_user(email: str, password: str) -> UserIdentity:
    normalized_email = normalize_email(email)
    if is_bootstrap_admin_email(normalized_email):
        raise UsernameAlreadyExistsError("Email is already registered.")

    existing = get_user_by_username(normalized_email)
    if existing is not None:
        raise UsernameAlreadyExistsError("Email is already registered.")

    stored_user = create_user(
        user_id=user_id_for_email(normalized_email),
        username=normalized_email,
        password_hash=create_password_hash(password),
    )
    if stored_user is None:
        raise UsernameAlreadyExistsError("Email is already registered.")

    return _stored_user_identity(stored_user)


def reset_user_password(user_id: str, new_password: str) -> bool:
    return update_user_password_hash(
        user_id=user_id,
        password_hash=create_password_hash(new_password),
    )


def verify_password_hash(password: str, encoded_hash: str) -> bool:
    try:
        algorithm, iterations_text, salt_hex, digest_hex = encoded_hash.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        iterations = int(iterations_text)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except (ValueError, TypeError):
        return False

    actual = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        iterations,
    )
    return hmac.compare_digest(actual, expected)


def create_password_hash(password: str, iterations: int = 260000) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        iterations,
    )
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def create_session(user: UserIdentity) -> str:
    _revoked_user_ids.discard(user.user_id)
    token = secrets.token_urlsafe(32)
    payload = user.model_dump_json()
    ttl = settings.AUTH_SESSION_TTL_SECONDS

    try:
        _redis.set(_session_key(token), payload, ex=ttl)
    except redis.RedisError:
        _memory_sessions[token] = (time.time() + ttl, user)

    return token


def get_user_for_token(token: str) -> UserIdentity | None:
    if not token:
        return None

    try:
        raw = _redis.get(_session_key(token))
    except redis.RedisError:
        raw = None

    if raw:
        try:
            user = UserIdentity.model_validate(json.loads(raw))
        except (json.JSONDecodeError, ValueError):
            return None
        return user if user.user_id not in _revoked_user_ids else None

    memory_entry = _memory_sessions.get(token)
    if not memory_entry:
        return None

    expires_at, user = memory_entry
    if expires_at < time.time():
        _memory_sessions.pop(token, None)
        return None
    return user if user.user_id not in _revoked_user_ids else None


def revoke_session(token: str) -> None:
    if not token:
        return

    try:
        _redis.delete(_session_key(token))
    except redis.RedisError:
        pass
    _memory_sessions.pop(token, None)


def revoke_user_sessions(user_id: str) -> None:
    _revoked_user_ids.add(user_id)
    redis_error = None
    try:
        for key in list(_redis.scan_iter(match="auth:session:*")):
            raw = _redis.get(key)
            if not raw:
                continue
            try:
                user = UserIdentity.model_validate(json.loads(raw))
            except (json.JSONDecodeError, ValueError):
                continue
            if hmac.compare_digest(user.user_id, user_id):
                _redis.delete(key)
    except redis.RedisError as exc:
        redis_error = exc

    for token, (_expires_at, user) in list(_memory_sessions.items()):
        if hmac.compare_digest(user.user_id, user_id):
            _memory_sessions.pop(token, None)

    if redis_error is not None:
        raise redis_error


def require_auth(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> AuthContext:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise_auth_error()

    user = get_user_for_token(credentials.credentials)
    if user is None:
        raise_auth_error()

    return AuthContext(token=credentials.credentials, user=user)


def require_admin(auth: AuthContext = Depends(require_auth)) -> AuthContext:
    if not auth.user.is_admin or auth.user.account_type != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required.",
        )
    return auth


def require_normal_user(auth: AuthContext = Depends(require_auth)) -> AuthContext:
    if auth.user.is_admin or auth.user.account_type == "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin accounts can only access user management.",
        )
    return auth


def raise_auth_error() -> None:
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def _verify_admin_password(password: str) -> bool:
    if settings.AUTH_ADMIN_PASSWORD_HASH:
        return verify_password_hash(password, settings.AUTH_ADMIN_PASSWORD_HASH)
    return hmac.compare_digest(password, settings.AUTH_ADMIN_PASSWORD)


def _stored_user_identity(stored_user: dict) -> UserIdentity:
    return UserIdentity(
        user_id=stored_user["user_id"],
        email=stored_user["username"],
        is_admin=False,
        account_type="user",
    )


def _session_key(token: str) -> str:
    return f"auth:session:{token}"
