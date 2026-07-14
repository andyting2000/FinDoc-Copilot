import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.config import settings
from app.main import app
from app.schemas.calculator import CalculatorRequest
from app.schemas.chat import ChatRequest, ClearHistoryRequest, ExtractRequest, SearchRequest
from app.services.auth_service import register_user


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "   "},
        {"question": "What is revenue?", "top_k": 0},
        {"question": "What is revenue?", "top_k": 21},
    ],
)
def test_chat_request_rejects_invalid_payloads(payload):
    with pytest.raises(ValidationError):
        ChatRequest(**payload)


def test_chat_request_accepts_valid_payload():
    request = ChatRequest(
        question="What is revenue?",
        use_user_documents=True,
        document_id="doc-1",
        filename="report.pdf",
        top_k=20,
    )

    assert request.question == "What is revenue?"
    assert request.use_user_documents is True
    assert request.document_id == "doc-1"
    assert request.filename == "report.pdf"
    assert request.top_k == 20


@pytest.mark.parametrize(
    "stale_field",
    ["useUserDocuments", "documentId", "document_name"],
)
def test_chat_request_rejects_stale_or_renamed_scope_fields(stale_field):
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ChatRequest(question="What is revenue?", **{stale_field: True})


def test_extract_and_search_requests_validate_required_text_and_top_k():
    with pytest.raises(ValidationError):
        ExtractRequest(instruction="   ", filename="report.pdf")
    with pytest.raises(ValidationError):
        ExtractRequest(instruction="extract revenue", filename="   ")
    with pytest.raises(ValidationError):
        SearchRequest(query="revenue", filename="report.pdf", top_k=99)

    assert SearchRequest(query="revenue", filename="", top_k=1).top_k == 1


def test_clear_history_request_requires_session_id():
    with pytest.raises(ValidationError):
        ClearHistoryRequest(session_id="   ")


@pytest.mark.parametrize(
    "payload",
    [
        {"operation": "add", "operands": ["1"]},
        {"operation": "divide", "operands": ["10", "2", "1"]},
        {"operation": "unsupported", "operands": ["1", "2"]},
    ],
)
def test_calculator_request_rejects_invalid_tool_payloads(payload):
    with pytest.raises(ValidationError):
        CalculatorRequest(**payload)


def test_calculator_request_accepts_decimal_string_operands():
    request = CalculatorRequest(operation="multiply", operands=["1.10", "2"])

    assert [str(operand) for operand in request.operands] == ["1.10", "2"]


def test_search_route_rejects_invalid_top_k_before_tool_call(monkeypatch):
    monkeypatch.setattr(
        "app.api.routes.search.embed_text",
        lambda _query: (_ for _ in ()).throw(AssertionError("embedding should not run")),
    )

    with TestClient(app) as client:
        headers = login_headers(client, monkeypatch, "payload-user", "password")
        response = client.post(
            "/api/search",
            headers=headers,
            json={"query": "revenue", "filename": "report.pdf", "top_k": 0},
        )

    assert response.status_code == 422
    assert "greater than or equal to 1" in response.text


def test_search_route_response_contract_for_empty_results(monkeypatch):
    monkeypatch.setattr(
        "app.api.routes.search.embed_text",
        lambda _query: [0.01] * settings.EMBEDDING_DIMENSION,
    )
    monkeypatch.setattr(
        "app.api.routes.search.search_hybrid_chunk_records",
        lambda **_kwargs: [],
    )

    with TestClient(app) as client:
        headers = login_headers(client, monkeypatch, "payload-search-user", "password")
        response = client.post(
            "/api/search",
            headers=headers,
            json={"query": "revenue", "filename": "report.pdf", "top_k": 3},
        )

    assert response.status_code == 200
    assert response.json() == {
        "query": "revenue",
        "filename": "report.pdf",
        "top_k": 3,
        "retrieval": "hybrid_rrf_bm25_vector",
        "results": [],
        "message": "No matching chunks found. Check the filename is correct.",
    }


def login_headers(client: TestClient, monkeypatch, username: str, password: str):
    _ = monkeypatch
    email = f"{username}@example.com"
    try:
        register_user(email, password)
    except Exception:
        pass

    login_response = client.post(
        "/api/auth/login",
        json={"email": email, "password": password},
    )
    token = login_response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}
