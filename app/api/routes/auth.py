import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app.schemas.auth import (
    AuthStatus,
    ChangePasswordRequest,
    ChangePasswordResponse,
    DeleteAccountRequest,
    DeleteAccountResponse,
    LoginRequest,
    LoginResponse,
    LogoutResponse,
)
from app.services.account_deletion_service import delete_user_owned_data
from app.services.auth_service import (
    AccountDeletionError,
    AuthContext,
    PasswordChangeError,
    change_user_password,
    create_session,
    delete_user_auth_record,
    is_registered_user,
    require_auth,
    require_normal_user,
    revoke_session,
    revoke_user_sessions,
    verify_credentials,
    verify_user_password,
)
from app.services.observability import log_event

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/register")
def register_disabled():
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="User registration is admin-only.",
    )


@router.post("/login", response_model=LoginResponse)
def login(request: LoginRequest):
    user = verify_credentials(request.email, request.password)
    if user is None:
        log_event(
            logger,
            "auth.login_failed",
            logging.WARNING,
            email=request.email,
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = create_session(user)
    log_event(logger, "auth.login_succeeded", user_id=user.user_id)
    return LoginResponse(access_token=token, user=user)


@router.get("/me", response_model=AuthStatus)
def me(auth: AuthContext = Depends(require_auth)):
    return AuthStatus(authenticated=True, user=auth.user)


@router.post("/logout", response_model=LogoutResponse)
def logout(auth: AuthContext = Depends(require_auth)):
    revoke_session(auth.token)
    log_event(logger, "auth.logout", user_id=auth.user.user_id)
    return LogoutResponse(message="Logged out.")


@router.post("/change-password", response_model=ChangePasswordResponse)
def change_password(
    request: ChangePasswordRequest,
    auth: AuthContext = Depends(require_normal_user),
):
    try:
        change_user_password(
            auth.user,
            current_password=request.current_password,
            new_password=request.new_password,
        )
    except PasswordChangeError as exc:
        log_event(
            logger,
            "auth.password_change_rejected",
            logging.WARNING,
            user_id=auth.user.user_id,
            reason=str(exc),
        )
        status_code = (
            status.HTTP_401_UNAUTHORIZED
            if str(exc) == "Current password is incorrect."
            else status.HTTP_400_BAD_REQUEST
        )
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    except Exception as exc:
        log_event(
            logger,
            "auth.password_change_failed",
            logging.ERROR,
            user_id=auth.user.user_id,
            reason=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Password change is unavailable.",
        ) from exc

    log_event(logger, "auth.password_changed", user_id=auth.user.user_id)
    return ChangePasswordResponse(message="Password updated.")


@router.post("/delete-account", response_model=DeleteAccountResponse)
def delete_account(
    request: DeleteAccountRequest,
    auth: AuthContext = Depends(require_normal_user),
):
    if request.confirmation_phrase != "DELETE":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail='Confirmation phrase must be exactly "DELETE".',
        )

    try:
        registered = is_registered_user(auth.user)
        password_ok = verify_user_password(auth.user, request.current_password)
    except Exception as exc:
        log_event(
            logger,
            "auth.account_delete_verification_failed",
            logging.ERROR,
            user_id=auth.user.user_id,
            reason=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Account deletion is unavailable.",
        ) from exc

    if not registered:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only registered user accounts can be deleted.",
        )
    if not password_ok:
        log_event(
            logger,
            "auth.account_delete_wrong_password",
            logging.WARNING,
            user_id=auth.user.user_id,
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Current password is incorrect.",
        )

    try:
        delete_user_owned_data(auth.user.user_id)
        delete_user_auth_record(auth.user)
    except AccountDeletionError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        log_event(
            logger,
            "auth.account_delete_failed",
            logging.ERROR,
            user_id=auth.user.user_id,
            reason=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Account deletion failed. Please try again.",
        ) from exc

    try:
        revoke_user_sessions(auth.user.user_id)
    except Exception as exc:
        log_event(
            logger,
            "auth.account_delete_session_revoke_failed",
            logging.WARNING,
            user_id=auth.user.user_id,
            reason=str(exc),
        )

    log_event(logger, "auth.account_deleted", user_id=auth.user.user_id)
    return DeleteAccountResponse(
        message="Account deleted.",
        deleted_user_id=auth.user.user_id,
    )
