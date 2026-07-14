from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app
from app.services.auth_service import register_user


def test_search_route_returns_hybrid_results_with_source_metadata(monkeypatch):
    email = "search-user@example.com"
    try:
        register_user(email, "search-password")
    except Exception:
        pass
    monkeypatch.setattr(
        "app.api.routes.search.embed_text",
        lambda _query: [0.01] * settings.EMBEDDING_DIMENSION,
    )

    calls = []

    def fake_hybrid_search(**kwargs):
        calls.append(kwargs)
        return [
            {
                "content": "Revenue was $10 million.",
                "document_id": "11111111-1111-1111-1111-111111111111",
                "filename": "report.pdf",
                "chunk_index": 2,
                "page_number": 1,
                "char_start": 40,
                "char_end": 65,
                "hybrid_score": 0.031,
                "vector_score": 0.8,
                "keyword_score": 1.2,
                "vector_rank": 2,
                "keyword_rank": 1,
            }
        ]

    monkeypatch.setattr(
        "app.api.routes.search.search_hybrid_chunk_records",
        fake_hybrid_search,
    )

    with TestClient(app) as client:
        login_response = client.post(
            "/api/auth/login",
            json={"email": email, "password": "search-password"},
        )
        token = login_response.json()["access_token"]
        response = client.post(
            "/api/search",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "query": "revenue",
                "filename": "report.pdf",
                "document_id": "11111111-1111-1111-1111-111111111111",
                "top_k": 3,
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["retrieval"] == "hybrid_rrf_bm25_vector"
    assert body["results"] == [
        {
            "content": "Revenue was $10 million.",
            "source": {
                "document_id": "11111111-1111-1111-1111-111111111111",
                "filename": "report.pdf",
                "chunk_index": 2,
                "page_number": 1,
                "char_start": 40,
                "char_end": 65,
            },
            "scores": {
                "hybrid_score": 0.031,
                "vector_score": 0.8,
                "keyword_score": 1.2,
                "vector_rank": 2,
                "keyword_rank": 1,
            },
        }
    ]
    assert calls == [
        {
            "query": "revenue",
            "query_embedding": [0.01] * settings.EMBEDDING_DIMENSION,
            "filename": "report.pdf",
            "top_k": 3,
            "owner_user_id": login_response.json()["user"]["user_id"],
            "document_id": "11111111-1111-1111-1111-111111111111",
        }
    ]
