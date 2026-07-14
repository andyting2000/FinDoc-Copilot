import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app.db.document_store import count_documents_by_owner, delete_documents_by_owner
from app.db.extraction_store import delete_extractions_by_owner
from app.db.user_store import get_user_by_user_id, list_users
from app.db.vector_store import delete_chunks_by_owner
from app.schemas.admin import (
    AdminCreateUserRequest,
    AdminMutationResponse,
    AdminResetPasswordRequest,
    AdminUserListResponse,
    AdminUserSummary,
)
from app.services.account_deletion_service import delete_registered_user_account
from app.services.auth_service import (
    AuthContext,
    UsernameAlreadyExistsError,
    is_bootstrap_admin_email,
    is_bootstrap_admin_user_id,
    register_user,
    require_admin,
    reset_user_password,
    revoke_user_sessions,
)
from app.services.observability import log_event
from app.services.session_service import clear_user_sessions, count_user_sessions
from app.services.upload_storage import delete_uploaded_pdfs_by_owner

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/users", response_model=AdminUserListResponse)
def admin_list_users(_auth: AuthContext = Depends(require_admin)):
    users = [
        _user_summary(user)
        for user in list_users()
        if not is_bootstrap_admin_email(user["username"])
    ]
    return AdminUserListResponse(users=users)


@router.post(
    "/users",
    response_model=AdminMutationResponse,
    status_code=status.HTTP_201_CREATED,
)
def admin_create_user(
    request: AdminCreateUserRequest,
    auth: AuthContext = Depends(require_admin),
):
    try:
        user = register_user(request.email, request.password)
    except UsernameAlreadyExistsError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except Exception as exc:
        log_event(
            logger,
            "admin.user_create_failed",
            logging.ERROR,
            admin_user_id=auth.user.user_id,
            reason=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="User creation is unavailable.",
        ) from exc

    log_event(
        logger,
        "admin.user_created",
        admin_user_id=auth.user.user_id,
        target_user_id=user.user_id,
    )
    return AdminMutationResponse(message="User created.", user_id=user.user_id)


@router.post(
    "/users/{user_id}/password",
    response_model=AdminMutationResponse,
)
def admin_reset_user_password(
    user_id: str,
    request: AdminResetPasswordRequest,
    auth: AuthContext = Depends(require_admin),
):
    target = _get_target_normal_user(user_id)
    updated = reset_user_password(target["user_id"], request.new_password)
    if not updated:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Password reset failed.",
        )

    try:
        revoke_user_sessions(target["user_id"])
    except Exception as exc:
        log_event(
            logger,
            "admin.user_password_reset_session_revoke_failed",
            logging.WARNING,
            admin_user_id=auth.user.user_id,
            target_user_id=target["user_id"],
            reason=str(exc),
        )

    log_event(
        logger,
        "admin.user_password_reset",
        admin_user_id=auth.user.user_id,
        target_user_id=target["user_id"],
    )
    return AdminMutationResponse(message="Password reset.", user_id=target["user_id"])


@router.delete("/users/{user_id}", response_model=AdminMutationResponse)
def admin_delete_user(
    user_id: str,
    auth: AuthContext = Depends(require_admin),
):
    if user_id == auth.user.user_id or is_bootstrap_admin_user_id(user_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Bootstrap admin cannot be deleted through user management.",
        )

    target = _get_target_normal_user(user_id)
    try:
        delete_registered_user_account(target)
    except Exception as exc:
        log_event(
            logger,
            "admin.user_delete_failed",
            logging.ERROR,
            admin_user_id=auth.user.user_id,
            target_user_id=target["user_id"],
            reason=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="User deletion failed.",
        ) from exc

    log_event(
        logger,
        "admin.user_deleted",
        admin_user_id=auth.user.user_id,
        target_user_id=target["user_id"],
    )
    return AdminMutationResponse(message="User deleted.", user_id=target["user_id"])


@router.delete("/users/{user_id}/pdfs", response_model=AdminMutationResponse)
def admin_clear_user_pdfs(
    user_id: str,
    auth: AuthContext = Depends(require_admin),
):
    target = _get_target_normal_user(user_id)
    try:
        delete_chunks_by_owner(target["user_id"])
        delete_extractions_by_owner(target["user_id"])
        delete_uploaded_pdfs_by_owner(target["user_id"])
        delete_documents_by_owner(target["user_id"])
    except Exception as exc:
        log_event(
            logger,
            "admin.user_pdfs_clear_failed",
            logging.ERROR,
            admin_user_id=auth.user.user_id,
            target_user_id=target["user_id"],
            reason=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Clearing uploaded PDFs failed.",
        ) from exc

    log_event(
        logger,
        "admin.user_pdfs_cleared",
        admin_user_id=auth.user.user_id,
        target_user_id=target["user_id"],
    )
    return AdminMutationResponse(
        message="Uploaded PDFs cleared.",
        user_id=target["user_id"],
    )


@router.delete("/users/{user_id}/chat-sessions", response_model=AdminMutationResponse)
def admin_clear_user_chat_sessions(
    user_id: str,
    auth: AuthContext = Depends(require_admin),
):
    target = _get_target_normal_user(user_id)
    try:
        clear_user_sessions(target["user_id"])
    except Exception as exc:
        log_event(
            logger,
            "admin.user_chats_clear_failed",
            logging.ERROR,
            admin_user_id=auth.user.user_id,
            target_user_id=target["user_id"],
            reason=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Clearing chat sessions failed.",
        ) from exc

    log_event(
        logger,
        "admin.user_chats_cleared",
        admin_user_id=auth.user.user_id,
        target_user_id=target["user_id"],
    )
    return AdminMutationResponse(
        message="Chat sessions cleared.",
        user_id=target["user_id"],
    )


def _get_target_normal_user(user_id: str) -> dict:
    if is_bootstrap_admin_user_id(user_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Bootstrap admin cannot be managed as a normal user.",
        )

    target = get_user_by_user_id(user_id)
    if target is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    if is_bootstrap_admin_email(target["username"]):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Bootstrap admin cannot be managed as a normal user.",
        )
    return target


def _user_summary(user: dict) -> AdminUserSummary:
    created_at = user.get("created_at")
    return AdminUserSummary(
        user_id=user["user_id"],
        email=user["username"],
        is_admin=False,
        account_type="user",
        created_at=created_at.isoformat() if created_at is not None else None,
        uploaded_pdf_count=count_documents_by_owner(user["user_id"]),
        chat_session_count=count_user_sessions(user["user_id"]),
        can_delete=True,
        can_reset_password=True,
    )
