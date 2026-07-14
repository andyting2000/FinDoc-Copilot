import uuid

from fastapi.testclient import TestClient

import scripts.delete_all_normal_users as cleanup_script
from app.core.config import settings
from app.db.document_store import get_document_by_id
from app.db.extraction_store import get_extraction, upsert_extraction
from app.db.user_store import get_user_by_username
from app.db.vector_store import get_chunks_by_document
from app.main import app
from app.services.account_deletion_service import (
    AccountDeletionError,
    delete_registered_user_account,
    is_protected_admin_user,
)
from app.services.auth_service import register_user
from app.services.memory_service import add_memory, recall_memories
from app.services.pdf_parser import ParsedPdf
from app.services.session_service import get_history
from app.worker import tasks as worker_tasks


def test_delete_script_selects_all_normal_users_and_skips_protected_admins(monkeypatch, capsys):
    users = [
        {"user_id": "user-a", "username": "a@example.com"},
        {"user_id": "user-b", "username": "b@example.com"},
        {"user_id": "admin-default", "username": "admin@app.my"},
        {"user_id": "admin-configured", "username": settings.AUTH_ADMIN_EMAIL},
        {"user_id": "flagged-admin", "username": "flagged@example.com", "is_admin": True},
    ]
    deleted = []
    monkeypatch.setattr(cleanup_script, "list_users", lambda: users)
    monkeypatch.setattr(cleanup_script, "delete_registered_user_account", lambda user: deleted.append(user["user_id"]))

    summary = cleanup_script.delete_all_normal_users()
    output = capsys.readouterr().out

    assert deleted == ["user-a", "user-b"]
    assert summary == {
        "total_normal_users_found": 2,
        "deleted_users_count": 2,
        "skipped_protected_users_count": 3,
        "errors": [],
    }
    assert "Total normal users found: 2" in output
    assert "Deleted users: 2" in output


def test_delete_script_main_succeeds_when_no_normal_users(monkeypatch, capsys):
    monkeypatch.setattr(cleanup_script, "list_users", lambda: [])

    exit_code = cleanup_script.main()
    output = capsys.readouterr().out

    assert exit_code == 0
    assert "Total normal users found: 0" in output
    assert "Deleted users: 0" in output


def test_delete_script_main_exits_nonzero_when_deletion_fails(monkeypatch, capsys):
    users = [{"user_id": "user-fails", "username": "fails@example.com"}]

    def fail_delete(_user):
        raise RuntimeError("cleanup failed")

    monkeypatch.setattr(cleanup_script, "list_users", lambda: users)
    monkeypatch.setattr(cleanup_script, "delete_registered_user_account", fail_delete)

    exit_code = cleanup_script.main()
    output = capsys.readouterr().out

    assert exit_code == 1
    assert "ERROR deleting user fails@example.com: cleanup failed" in output
    assert "Errors: 1" in output


def test_protected_admin_detection_covers_default_configured_and_flagged_admins(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_ADMIN_EMAIL", "configured-admin@example.com")

    assert is_protected_admin_user({"user_id": "x", "username": "admin@app.my"})
    assert is_protected_admin_user({"user_id": "x", "username": "configured-admin@example.com"})
    assert is_protected_admin_user({"user_id": "x", "username": "flagged@example.com", "is_admin": True})
    assert not is_protected_admin_user({"user_id": "x", "username": "normal@example.com"})


def test_delete_registered_user_account_reuses_full_cleanup_path(monkeypatch):
    patch_pdf_pipeline(monkeypatch)
    monkeypatch.setattr(
        "app.api.routes.chat.stream_answer",
        lambda _context, _question, _history: iter(["Stored answer."]),
    )
    email = unique_email("script-delete")
    session_id = f"script-delete-session-{uuid.uuid4().hex}"
    content = f"%PDF script delete {uuid.uuid4().hex}".encode("utf-8")

    with TestClient(app) as client:
        user = create_user_and_login(client, email)
        token = user["headers"]["Authorization"].removeprefix("Bearer ")
        upload_response = client.post(
            "/api/pdfs/upload",
            headers=user["headers"],
            files={"file": ("script-delete.pdf", content, "application/pdf")},
        )
        document_id = upload_response.json()["document_id"]
        upsert_extraction(
            document_id=document_id,
            owner_user_id=user["user"]["user_id"],
            status="succeeded",
            data={"company_name": "Script Delete"},
        )
        add_memory(user["user"]["user_id"], "My base currency is USD.")
        chat_response = client.post(
            "/api/chat/stream",
            headers=user["headers"],
            json={"question": "Remember this script cleanup chat", "session_id": session_id},
        )
        delete_registered_user_account(
            {"user_id": user["user"]["user_id"], "username": user["user"]["email"]}
        )
        me_after_delete = client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        )

    assert upload_response.status_code == 200
    assert chat_response.status_code == 200
    assert get_user_by_username(email) is None
    assert me_after_delete.status_code == 401
    assert get_document_by_id(document_id, user["user"]["user_id"]) is None
    assert get_extraction(document_id, user["user"]["user_id"]) is None
    assert get_chunks_by_document(document_id, user["user"]["user_id"]) == []
    assert get_history(session_id, user["user"]["user_id"]) == []
    assert recall_memories(user["user"]["user_id"], "What is my base currency?").memories == []


def test_delete_registered_user_account_rejects_protected_admin():
    try:
        delete_registered_user_account({"user_id": "admin-row", "username": "admin@app.my"})
    except AccountDeletionError as exc:
        assert "Protected admin account" in str(exc)
    else:
        raise AssertionError("Protected admin account was not rejected.")


def create_user_and_login(
    client: TestClient,
    email: str,
    password: str = "ValidPass123",
):
    register_user(email, password)
    response = client.post(
        "/api/auth/login",
        json={"email": email, "password": password},
    )
    assert response.status_code == 200
    body = response.json()
    return {
        "headers": {"Authorization": f"Bearer {body['access_token']}"},
        "user": body["user"],
    }


def patch_pdf_pipeline(monkeypatch):
    def fake_extract(_file_bytes):
        return ParsedPdf(
            text="Revenue was $10 million.",
            total_pages=1,
            chunks=[
                {
                    "chunk_index": 0,
                    "content": "Revenue was $10 million.",
                    "page_number": 1,
                    "char_start": 0,
                    "char_end": 24,
                }
            ],
            parser="azure_di",
        )

    def fake_embed(chunks):
        return [[0.01] * settings.EMBEDDING_DIMENSION for _chunk in chunks]

    monkeypatch.setattr("app.services.pdf_indexing_service.parse_pdf_for_indexing", fake_extract)
    monkeypatch.setattr("app.services.pdf_indexing_service.embed_batch", fake_embed)
    monkeypatch.setattr(
        "app.api.routes.pdfs.index_pdf_document.apply_async",
        lambda *, args, queue: worker_tasks.index_pdf_document.run(*args),
    )


def unique_email(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}@example.com"
