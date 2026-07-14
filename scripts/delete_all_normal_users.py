# This script deletes all normal users and their owned data,
# except explicitly protected users.
# Use only for local/demo cleanup or after backing up the database.

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Iterable


# ---------------------------------------------------------------------------
# Repository bootstrap
# ---------------------------------------------------------------------------
# When running:
#   python -B scripts/delete_all_normal_users.py
#
# Python normally places only the scripts/ directory on sys.path.
# Add the repository root first so the "app" package can be imported.
ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------------
# Dynamic app imports
# ---------------------------------------------------------------------------
# Use importlib instead of top-level "from app..." imports.
# This prevents Ruff/isort/VS Code organize-imports from moving app imports
# above the sys.path bootstrap during save.
_user_store_module = importlib.import_module("app.db.user_store")
_account_deletion_module = importlib.import_module(
    "app.services.account_deletion_service"
)

list_users = _user_store_module.list_users
delete_registered_user_account = (
    _account_deletion_module.delete_registered_user_account
)
is_protected_admin_user = (
    _account_deletion_module.is_protected_admin_user
)


# ---------------------------------------------------------------------------
# Cleanup protection
# ---------------------------------------------------------------------------
# These normal-user accounts must survive bulk cleanup.
PROTECTED_NORMAL_USER_EMAILS = {
    "rag-eval@test.my",
}


def delete_all_normal_users(
    users: Iterable[dict] | None = None,
) -> dict:
    """
    Delete all non-protected users and their owned data.

    Protected accounts:
    1. Existing protected admin/bootstrap users.
    2. Explicitly protected normal users listed in
       PROTECTED_NORMAL_USER_EMAILS.
    """
    all_users = list(list_users() if users is None else users)

    users_to_delete = [
        user
        for user in all_users
        if not _is_protected_cleanup_user(user)
    ]

    skipped_users = [
        user
        for user in all_users
        if _is_protected_cleanup_user(user)
    ]

    errors: list[dict] = []
    deleted_count = 0

    # Preserve the existing summary/output contract.
    print(f"Total normal users found: {len(users_to_delete)}")
    print(f"Skipped protected users: {len(skipped_users)}")

    for user in skipped_users:
        print(
            "Protected user preserved: "
            f"{_display_username(user)}"
        )

    for user in users_to_delete:
        username = _display_username(user)

        try:
            delete_registered_user_account(user)
            deleted_count += 1
            print(f"Deleted user: {username}")

        except Exception as exc:
            errors.append(
                {
                    "user_id": user.get("user_id"),
                    "username": username,
                    "error": str(exc),
                }
            )

            print(
                f"ERROR deleting user {username}: {exc}"
            )

    print(f"Deleted users: {deleted_count}")
    print(f"Errors: {len(errors)}")

    return {
        "total_normal_users_found": len(users_to_delete),
        "deleted_users_count": deleted_count,
        "skipped_protected_users_count": len(skipped_users),
        "errors": errors,
    }


def _is_protected_cleanup_user(user: dict) -> bool:
    """
    Return True when the user must survive bulk cleanup.
    """
    # Preserve existing protected admin/bootstrap users.
    if is_protected_admin_user(user):
        return True

    # Protect explicitly listed normal-user accounts.
    candidate_identifiers = {
        _normalize_identifier(user.get("email")),
        _normalize_identifier(user.get("username")),
    }

    protected_identifiers = {
        _normalize_identifier(email)
        for email in PROTECTED_NORMAL_USER_EMAILS
    }

    return bool(
        candidate_identifiers & protected_identifiers
    )


def _normalize_identifier(
    value: object | None,
) -> str:
    """
    Normalize email/username values for safe comparison.
    """
    if value is None:
        return ""

    return str(value).strip().lower()


def _display_username(user: dict) -> str:
    """
    Return the best available human-readable user identifier.
    """
    value = (
        user.get("username")
        or user.get("email")
        or user.get("user_id")
        or "<unknown>"
    )

    return str(value)


def main() -> int:
    summary = delete_all_normal_users()

    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
