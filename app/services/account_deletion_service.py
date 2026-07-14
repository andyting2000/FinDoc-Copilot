from collections.abc import Mapping

from app.core.config import settings
from app.db.document_store import delete_documents_by_owner
from app.db.extraction_store import delete_extractions_by_owner
from app.db.user_store import delete_user_by_user_id
from app.db.vector_store import delete_chunks_by_owner
from app.schemas.auth import normalize_email_value
from app.services.auth_service import (
    AccountDeletionError,
    is_bootstrap_admin_email,
    is_bootstrap_admin_user_id,
    revoke_user_sessions,
)
from app.services.memory_service import delete_user_memories
from app.services.session_service import clear_user_sessions
from app.services.upload_storage import delete_uploaded_pdfs_by_owner

DEFAULT_PROTECTED_ADMIN_EMAIL = "admin@app.my"


def delete_user_owned_data(user_id: str) -> None:
    # Delete derived data before metadata so no orphaned vectors or snapshots remain.
    delete_chunks_by_owner(user_id)
    delete_extractions_by_owner(user_id)
    delete_uploaded_pdfs_by_owner(user_id)
    delete_documents_by_owner(user_id)
    clear_user_sessions(user_id)
    delete_user_memories(user_id)


def delete_registered_user_account(user: Mapping) -> None:
    if is_protected_admin_user(user):
        raise AccountDeletionError("Protected admin account cannot be deleted.")

    user_id = str(user.get("user_id") or "")
    if not user_id:
        raise AccountDeletionError("User id is required.")

    delete_user_owned_data(user_id)
    deleted = delete_user_by_user_id(user_id)
    if not deleted:
        raise AccountDeletionError("User auth row was not deleted.")
    revoke_user_sessions(user_id)


def is_protected_admin_user(user: Mapping) -> bool:
    if bool(user.get("is_admin")):
        return True

    user_id = str(user.get("user_id") or "")
    if user_id and is_bootstrap_admin_user_id(user_id):
        return True

    username = _normalized_username(user)
    if not username:
        return False
    if username in protected_admin_emails():
        return True
    return is_bootstrap_admin_email(username)


def protected_admin_emails() -> set[str]:
    emails = {DEFAULT_PROTECTED_ADMIN_EMAIL, settings.AUTH_ADMIN_EMAIL}
    return {
        normalize_email_value(email)
        for email in emails
        if isinstance(email, str) and email.strip()
    }


def _normalized_username(user: Mapping) -> str:
    username = user.get("username") or user.get("email") or ""
    if not isinstance(username, str):
        return ""
    return normalize_email_value(username)
