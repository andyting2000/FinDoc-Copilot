import datetime
import json
import subprocess
import sys
import uuid

from fastapi.testclient import TestClient

from app.core.config import settings
from app.db.document_store import get_document_by_id
from app.db.extraction_store import get_extraction, upsert_extraction
from app.db.vector_store import get_chunks_by_document
from app.main import app
from app.services.auth_service import (
    admin_user_id,
    create_password_hash,
    register_user,
    user_id_for_email,
    verify_password_hash,
)
from app.services.memory_service import add_memory, recall_memories
from app.services.pdf_parser import ParsedPdf
from app.services.session_service import get_history
from app.worker import tasks as worker_tasks


def test_public_registration_is_disabled():
    email = unique_email("public-register")

    with TestClient(app) as client:
        response = client.post(
            "/api/auth/register",
            json={
                "email": email,
                "password": "ValidPass123",
                "confirm_password": "ValidPass123",
            },
        )
        login_response = client.post(
            "/api/auth/login",
            json={"email": email, "password": "ValidPass123"},
        )

    assert response.status_code == 403
    assert response.json()["detail"] == "User registration is admin-only."
    assert login_response.status_code == 401


def test_email_validation_rejects_invalid_admin_create_payloads():
    invalid_emails = [
        "andy",
        "andy@",
        "andy.com",
        "andy @email.com",
        "@email.com",
        "andy@email",
    ]

    with TestClient(app) as client:
        admin = login_admin(client)
        responses = [
            client.post(
                "/api/admin/users",
                headers=admin["headers"],
                json={
                    "email": email,
                    "password": "ValidPass123",
                    "confirm_password": "ValidPass123",
                },
            )
            for email in invalid_emails
        ]

    assert [response.status_code for response in responses] == [422] * len(invalid_emails)


def test_admin_can_create_email_user_and_duplicates_are_case_insensitive():
    email = unique_email("normal")

    with TestClient(app) as client:
        admin = login_admin(client)
        create_response = client.post(
            "/api/admin/users",
            headers=admin["headers"],
            json={
                "email": email.upper(),
                "password": "ValidPass123",
                "confirm_password": "ValidPass123",
            },
        )
        duplicate_response = client.post(
            "/api/admin/users",
            headers=admin["headers"],
            json={
                "email": email,
                "password": "ValidPass456",
                "confirm_password": "ValidPass456",
            },
        )
        login_response = client.post(
            "/api/auth/login",
            json={"email": email.upper(), "password": "ValidPass123"},
        )

    assert create_response.status_code == 201
    assert duplicate_response.status_code == 409
    assert duplicate_response.json()["detail"] == "Email is already registered."
    assert login_response.status_code == 200
    assert login_response.json()["user"] == {
        "user_id": user_id_for_email(email),
        "email": email,
        "is_admin": False,
        "account_type": "user",
    }


def test_admin_login_defaults_and_me_are_management_only(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_ADMIN_EMAIL", "admin@app.my")
    monkeypatch.setattr(settings, "AUTH_ADMIN_PASSWORD", "p@ssw0rd")
    monkeypatch.setattr(settings, "AUTH_ADMIN_PASSWORD_HASH", "")

    with TestClient(app) as client:
        login_response = client.post(
            "/api/auth/login",
            json={"email": "ADMIN@APP.MY", "password": "p@ssw0rd"},
        )
        token = login_response.json()["access_token"]
        me_response = client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        )
        pdfs_response = client.get(
            "/api/pdfs",
            headers={"Authorization": f"Bearer {token}"},
        )

    assert login_response.status_code == 200
    user = login_response.json()["user"]
    assert user["email"] == "admin@app.my"
    assert user["user_id"] == admin_user_id()
    assert user["is_admin"] is True
    assert user["account_type"] == "admin"
    assert me_response.json()["user"] == user
    assert pdfs_response.status_code == 403
    assert pdfs_response.json()["detail"] == "Admin accounts can only access user management."


def test_admin_password_hash_takes_precedence(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_ADMIN_EMAIL", "admin@app.my")
    monkeypatch.setattr(settings, "AUTH_ADMIN_PASSWORD", "ignored-password")
    monkeypatch.setattr(
        settings,
        "AUTH_ADMIN_PASSWORD_HASH",
        create_password_hash("RealAdminPass123"),
    )

    with TestClient(app) as client:
        hash_password_login = client.post(
            "/api/auth/login",
            json={"email": "admin@app.my", "password": "RealAdminPass123"},
        )
        plaintext_login = client.post(
            "/api/auth/login",
            json={"email": "admin@app.my", "password": "ignored-password"},
        )

    assert hash_password_login.status_code == 200
    assert plaintext_login.status_code == 401


def test_admin_endpoints_reject_unauthenticated_and_normal_users():
    with TestClient(app) as client:
        normal = create_user_and_login(client, unique_email("not-admin"))
        unauthenticated = client.get("/api/admin/users")
        normal_response = client.get("/api/admin/users", headers=normal["headers"])

    assert unauthenticated.status_code == 401
    assert normal_response.status_code == 403


def test_admin_lists_users_without_password_hashes():
    email = unique_email("listed")

    with TestClient(app) as client:
        admin = login_admin(client)
        create_response = client.post(
            "/api/admin/users",
            headers=admin["headers"],
            json={
                "email": email,
                "password": "ValidPass123",
                "confirm_password": "ValidPass123",
            },
        )
        list_response = client.get("/api/admin/users", headers=admin["headers"])

    assert create_response.status_code == 201
    assert list_response.status_code == 200
    listed = [user for user in list_response.json()["users"] if user["email"] == email]
    assert listed
    assert listed[0]["is_admin"] is False
    assert listed[0]["account_type"] == "user"
    assert listed[0]["can_delete"] is True
    assert listed[0]["can_reset_password"] is True
    assert "password_hash" not in listed[0]
    assert all(user["email"] != "admin@app.my" for user in list_response.json()["users"])


def test_admin_user_list_includes_scoped_usage_counts_without_sensitive_content(monkeypatch):
    patch_pdf_pipeline(monkeypatch)
    monkeypatch.setattr(
        "app.api.routes.chat.stream_answer",
        lambda _context, _question, _history: iter(["Private chat answer."]),
    )
    target_email = unique_email("usage-target")
    other_email = unique_email("usage-other")

    with TestClient(app) as client:
        admin = login_admin(client)
        target = create_user_and_login(client, target_email)
        other = create_user_and_login(client, other_email)
        for index in range(2):
            upload_response = client.post(
                "/api/pdfs/upload",
                headers=target["headers"],
                files={
                    "file": (
                        f"target-{index}.pdf",
                        f"%PDF target scoped {uuid.uuid4().hex}".encode("utf-8"),
                        "application/pdf",
                    )
                },
            )
            assert upload_response.status_code == 200
        other_upload = client.post(
            "/api/pdfs/upload",
            headers=other["headers"],
            files={
                "file": (
                    "other.pdf",
                    f"%PDF other scoped {uuid.uuid4().hex}".encode("utf-8"),
                    "application/pdf",
                )
            },
        )
        assert other_upload.status_code == 200
        for index in range(2):
            chat_response = client.post(
                "/api/chat/stream",
                headers=target["headers"],
                json={
                    "question": f"Target private chat content {index}",
                    "session_id": f"target-usage-{uuid.uuid4().hex}",
                },
            )
            assert chat_response.status_code == 200
        other_chat_response = client.post(
            "/api/chat/stream",
            headers=other["headers"],
            json={
                "question": "Other private chat content",
                "session_id": f"other-usage-{uuid.uuid4().hex}",
            },
        )
        assert other_chat_response.status_code == 200
        list_response = client.get("/api/admin/users", headers=admin["headers"])

    assert list_response.status_code == 200
    users = list_response.json()["users"]
    by_email = {user["email"]: user for user in users}
    assert by_email[target_email]["uploaded_pdf_count"] == 2
    assert by_email[target_email]["chat_session_count"] == 2
    assert by_email[other_email]["uploaded_pdf_count"] == 1
    assert by_email[other_email]["chat_session_count"] == 1

    response_text = json.dumps(list_response.json())
    forbidden_fragments = [
        "password_hash",
        "pbkdf2",
        "token",
        "secret",
        "Private chat answer",
        "Target private chat content",
        "Other private chat content",
        "%PDF target scoped",
        "%PDF other scoped",
    ]
    assert all(fragment not in response_text for fragment in forbidden_fragments)


def test_admin_can_reset_user_password_and_revoke_old_password():
    email = unique_email("reset")

    with TestClient(app) as client:
        admin = login_admin(client)
        normal = create_user_and_login(client, email, "OldPass123")
        reset_response = client.post(
            f"/api/admin/users/{normal['user']['user_id']}/password",
            headers=admin["headers"],
            json={
                "new_password": "NewPass456",
                "confirm_password": "NewPass456",
            },
        )
        old_login = client.post(
            "/api/auth/login",
            json={"email": email, "password": "OldPass123"},
        )
        new_login = client.post(
            "/api/auth/login",
            json={"email": email.upper(), "password": "NewPass456"},
        )

    assert reset_response.status_code == 200
    assert old_login.status_code == 401
    assert new_login.status_code == 200


def test_admin_cannot_manage_bootstrap_admin_through_user_endpoints():
    with TestClient(app) as client:
        admin = login_admin(client)
        reset_response = client.post(
            f"/api/admin/users/{admin['user']['user_id']}/password",
            headers=admin["headers"],
            json={
                "new_password": "NewAdminPass123",
                "confirm_password": "NewAdminPass123",
            },
        )
        delete_response = client.delete(
            f"/api/admin/users/{admin['user']['user_id']}",
            headers=admin["headers"],
        )

    assert reset_response.status_code == 400
    assert delete_response.status_code == 400


def test_admin_can_clear_target_user_pdfs_without_touching_other_users(monkeypatch):
    patch_pdf_pipeline(monkeypatch)
    target_content = f"%PDF target clear {uuid.uuid4().hex}".encode("utf-8")
    other_content = f"%PDF other clear {uuid.uuid4().hex}".encode("utf-8")

    with TestClient(app) as client:
        admin = login_admin(client)
        target = create_user_and_login(client, unique_email("clear-pdfs-target"))
        other = create_user_and_login(client, unique_email("clear-pdfs-other"))
        target_upload = client.post(
            "/api/pdfs/upload",
            headers=target["headers"],
            files={"file": ("target.pdf", target_content, "application/pdf")},
        )
        other_upload = client.post(
            "/api/pdfs/upload",
            headers=other["headers"],
            files={"file": ("other.pdf", other_content, "application/pdf")},
        )
        target_doc_id = target_upload.json()["document_id"]
        other_doc_id = other_upload.json()["document_id"]
        upsert_extraction(
            document_id=target_doc_id,
            owner_user_id=target["user"]["user_id"],
            status="succeeded",
            data={"company_name": "Target"},
        )
        upsert_extraction(
            document_id=other_doc_id,
            owner_user_id=other["user"]["user_id"],
            status="succeeded",
            data={"company_name": "Other"},
        )
        clear_response = client.delete(
            f"/api/admin/users/{target['user']['user_id']}/pdfs",
            headers=admin["headers"],
        )
        list_response = client.get("/api/admin/users", headers=admin["headers"])

    assert target_upload.status_code == 200
    assert other_upload.status_code == 200
    assert clear_response.status_code == 200
    assert get_document_by_id(target_doc_id, target["user"]["user_id"]) is None
    assert get_chunks_by_document(target_doc_id, target["user"]["user_id"]) == []
    assert get_extraction(target_doc_id, target["user"]["user_id"]) is None
    assert get_document_by_id(other_doc_id, other["user"]["user_id"]) is not None
    assert get_chunks_by_document(other_doc_id, other["user"]["user_id"])
    assert get_extraction(other_doc_id, other["user"]["user_id"]) is not None
    by_email = {user["email"]: user for user in list_response.json()["users"]}
    assert by_email[target["user"]["email"]]["uploaded_pdf_count"] == 0
    assert by_email[other["user"]["email"]]["uploaded_pdf_count"] == 1


def test_admin_can_clear_target_user_chat_sessions_without_touching_other_users(monkeypatch):
    monkeypatch.setattr(
        "app.api.routes.chat.stream_answer",
        lambda _context, _question, _history: iter(["Stored answer."]),
    )
    target_session_id = f"target-chat-{uuid.uuid4().hex}"
    other_session_id = f"other-chat-{uuid.uuid4().hex}"

    with TestClient(app) as client:
        admin = login_admin(client)
        target = create_user_and_login(client, unique_email("clear-chat-target"))
        other = create_user_and_login(client, unique_email("clear-chat-other"))
        target_stream = client.post(
            "/api/chat/stream",
            headers=target["headers"],
            json={"question": "Target chat", "session_id": target_session_id},
        )
        other_stream = client.post(
            "/api/chat/stream",
            headers=other["headers"],
            json={"question": "Other chat", "session_id": other_session_id},
        )
        clear_response = client.delete(
            f"/api/admin/users/{target['user']['user_id']}/chat-sessions",
            headers=admin["headers"],
        )
        list_response = client.get("/api/admin/users", headers=admin["headers"])

    assert target_stream.status_code == 200
    assert other_stream.status_code == 200
    assert clear_response.status_code == 200
    assert get_history(target_session_id, target["user"]["user_id"]) == []
    assert get_history(other_session_id, other["user"]["user_id"]) != []
    by_email = {user["email"]: user for user in list_response.json()["users"]}
    assert by_email[target["user"]["email"]]["chat_session_count"] == 0
    assert by_email[other["user"]["email"]]["chat_session_count"] == 1


def test_admin_can_delete_target_user_and_cleanup_all_scoped_data(monkeypatch):
    patch_pdf_pipeline(monkeypatch)
    monkeypatch.setattr(
        "app.api.routes.chat.stream_answer",
        lambda _context, _question, _history: iter(["Stored answer."]),
    )
    email = unique_email("delete-target")
    password = "ValidPass123"
    session_id = f"delete-user-session-{uuid.uuid4().hex}"
    content = f"%PDF delete user {uuid.uuid4().hex}".encode("utf-8")

    with TestClient(app) as client:
        admin = login_admin(client)
        target = create_user_and_login(client, email, password)
        target_token = target["headers"]["Authorization"].removeprefix("Bearer ")
        upload_response = client.post(
            "/api/pdfs/upload",
            headers=target["headers"],
            files={"file": ("delete-user.pdf", content, "application/pdf")},
        )
        document_id = upload_response.json()["document_id"]
        upsert_extraction(
            document_id=document_id,
            owner_user_id=target["user"]["user_id"],
            status="succeeded",
            data={"company_name": "Delete Target"},
        )
        add_memory(target["user"]["user_id"], "My base currency is SGD.")
        chat_response = client.post(
            "/api/chat/stream",
            headers=target["headers"],
            json={"question": "Remember this chat", "session_id": session_id},
        )
        delete_response = client.delete(
            f"/api/admin/users/{target['user']['user_id']}",
            headers=admin["headers"],
        )
        login_again = client.post(
            "/api/auth/login",
            json={"email": email, "password": password},
        )
        me_after_delete = client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {target_token}"},
        )

    assert upload_response.status_code == 200
    assert chat_response.status_code == 200
    assert delete_response.status_code == 200
    assert login_again.status_code == 401
    assert me_after_delete.status_code == 401
    assert get_document_by_id(document_id, target["user"]["user_id"]) is None
    assert get_extraction(document_id, target["user"]["user_id"]) is None
    assert get_chunks_by_document(document_id, target["user"]["user_id"]) == []
    assert get_history(session_id, target["user"]["user_id"]) == []
    assert recall_memories(target["user"]["user_id"], "What is my base currency?").memories == []


def test_admin_token_is_rejected_from_normal_workspace_endpoints(monkeypatch):
    patch_pdf_pipeline(monkeypatch)

    with TestClient(app) as client:
        admin = login_admin(client)
        headers = admin["headers"]
        responses = [
            client.get("/api/pdfs", headers=headers),
            client.post(
                "/api/pdfs/upload",
                headers=headers,
                files={"file": ("statement.pdf", b"%PDF admin", "application/pdf")},
            ),
            client.post(
                "/api/chat/stream",
                headers=headers,
                json={"question": "Hello", "session_id": "admin-chat"},
            ),
            client.get("/api/chat/sessions", headers=headers),
            client.post(
                "/api/search",
                headers=headers,
                json={"query": "revenue", "filename": "statement.pdf"},
            ),
            client.get(
                f"/api/pdfs/{uuid.uuid4()}/extraction",
                headers=headers,
            ),
            client.post(
                "/api/calculator/calculate",
                headers=headers,
                json={"operation": "add", "operands": ["1", "2"]},
            ),
        ]

    assert [response.status_code for response in responses] == [403] * len(responses)
    assert all(
        response.json()["detail"] == "Admin accounts can only access user management."
        for response in responses
    )


def test_normal_user_change_password_still_works():
    email = unique_email("change-password")

    with TestClient(app) as client:
        user = create_user_and_login(client, email, "OldPass123")
        change_response = client.post(
            "/api/auth/change-password",
            headers=user["headers"],
            json={
                "current_password": "OldPass123",
                "new_password": "NewPass456",
                "confirm_new_password": "NewPass456",
            },
        )
        old_login = client.post(
            "/api/auth/login",
            json={"email": email, "password": "OldPass123"},
        )
        new_login = client.post(
            "/api/auth/login",
            json={"email": email, "password": "NewPass456"},
        )

    assert change_response.status_code == 200
    assert old_login.status_code == 401
    assert new_login.status_code == 200


def test_normal_user_delete_account_still_works(monkeypatch):
    patch_pdf_pipeline(monkeypatch)
    email = unique_email("delete-account")
    session_id = f"delete-account-session-{uuid.uuid4().hex}"
    content = f"%PDF account delete {uuid.uuid4().hex}".encode("utf-8")

    with TestClient(app) as client:
        user = create_user_and_login(client, email, "ValidPass123")
        upload_response = client.post(
            "/api/pdfs/upload",
            headers=user["headers"],
            files={"file": ("delete-account.pdf", content, "application/pdf")},
        )
        document_id = upload_response.json()["document_id"]
        upsert_extraction(
            document_id=document_id,
            owner_user_id=user["user"]["user_id"],
            status="succeeded",
            data={"company_name": "Example Co"},
        )
        add_memory(user["user"]["user_id"], "My base currency is SGD.")
        delete_response = client.post(
            "/api/auth/delete-account",
            headers=user["headers"],
            json={
                "confirmation_phrase": "DELETE",
                "current_password": "ValidPass123",
            },
        )
        login_again = client.post(
            "/api/auth/login",
            json={"email": email, "password": "ValidPass123"},
        )

    assert upload_response.status_code == 200
    assert delete_response.status_code == 200
    assert login_again.status_code == 401
    assert get_document_by_id(document_id, user["user"]["user_id"]) is None
    assert get_extraction(document_id, user["user"]["user_id"]) is None
    assert get_chunks_by_document(document_id, user["user"]["user_id"]) == []
    assert get_history(session_id, user["user"]["user_id"]) == []
    assert recall_memories(user["user"]["user_id"], "What is my base currency?").memories == []


def test_password_hash_utility_output_verifies():
    password = "UtilityPass123"
    result = subprocess.run(
        [sys.executable, "scripts/hash_password.py", password],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )

    output = result.stdout.strip()
    assert output.startswith("AUTH_ADMIN_PASSWORD_HASH=pbkdf2_sha256$")
    encoded_hash = output.split("=", 1)[1]
    assert verify_password_hash(password, encoded_hash)
    assert not verify_password_hash("wrong-password", encoded_hash)


def test_normal_users_keep_pdf_list_isolation(monkeypatch):
    requested_user_ids = []

    def fake_list_documents(owner_user_id):
        requested_user_ids.append(owner_user_id)
        return [
            {
                "document_id": f"11111111-1111-1111-1111-{owner_user_id[:12]}",
                "filename": f"{owner_user_id}.pdf",
                "content_hash": "hash",
                "total_pages": 1,
                "chunks_stored": 1,
                "status": "indexed",
                "error_message": None,
                "created_at": datetime.datetime(2026, 4, 19, tzinfo=datetime.UTC),
                "updated_at": datetime.datetime(2026, 4, 19, tzinfo=datetime.UTC),
            }
        ]

    monkeypatch.setattr("app.api.routes.pdfs.list_documents", fake_list_documents)

    with TestClient(app) as client:
        first_user = create_user_and_login(client, unique_email("scope-a"))
        second_user = create_user_and_login(client, unique_email("scope-b"))
        first_response = client.get("/api/pdfs", headers=first_user["headers"])
        second_response = client.get("/api/pdfs", headers=second_user["headers"])

    assert first_response.status_code == 200
    assert second_response.status_code == 200
    assert requested_user_ids == [
        first_user["user"]["user_id"],
        second_user["user"]["user_id"],
    ]


def login_admin(client: TestClient, password: str = "p@ssw0rd"):
    response = client.post(
        "/api/auth/login",
        json={"email": "admin@app.my", "password": password},
    )
    assert response.status_code == 200
    body = response.json()
    return {
        "headers": {"Authorization": f"Bearer {body['access_token']}"},
        "user": body["user"],
    }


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
