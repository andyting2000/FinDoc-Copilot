import uuid

import pytest

from app.core.config import settings
from app.db import vector_store


class FakeConnection:
    def __init__(self, cursor):
        self._cursor = cursor
        self.committed = False
        self.rolled_back = False

    def cursor(self):
        return self._cursor

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolled_back = True


def test_store_chunks_persists_azure_di_source_metadata_and_4096_dimensional_embedding(monkeypatch):
    executed = []

    class FakeCursor:
        def execute(self, sql, params=None):
            executed.append((str(sql), params))

    connection = FakeConnection(FakeCursor())
    monkeypatch.setattr(vector_store, "get_conn", lambda: connection)
    monkeypatch.setattr(vector_store, "release_conn", lambda _conn: None)

    document_id = str(uuid.uuid4())
    vector_store.store_chunks(
        [
            {
                "chunk_index": 0,
                "page_number": 2,
                "char_start": 128,
                "char_end": 196,
                "source_type": "table",
                "table_index": 4,
                "section_heading": "Statement of Financial Position",
                "line_start_index": 8,
                "line_end_index": 8,
                "line_spans": [
                    {
                        "line_index": 8,
                        "start": 128,
                        "end": 196,
                        "text": "Revenue was $10 million.",
                    }
                ],
                "content": "Revenue was $10 million.",
                "embedding": [0.01] * settings.EMBEDDING_DIMENSION,
            }
        ],
        filename="report.pdf",
        document_id=document_id,
        owner_user_id="user-1",
    )

    insert_sql, insert_params = executed[0]
    assert "page_number" in insert_sql
    assert "char_start" in insert_sql
    assert "char_end" in insert_sql
    assert "source_type" in insert_sql
    assert "table_index" in insert_sql
    assert "section_heading" in insert_sql
    assert "line_spans" in insert_sql
    assert insert_params[:7] == (
        "report.pdf",
        document_id,
        "user-1",
        0,
        2,
        128,
        196,
    )
    assert insert_params[7:12] == (
        "table",
        4,
        "Statement of Financial Position",
        8,
        8,
    )
    assert insert_params[12].adapted == [
        {
            "line_index": 8,
            "start": 128,
            "end": 196,
            "text": "Revenue was $10 million.",
        }
    ]
    assert insert_params[13] == "Revenue was $10 million."
    assert len(insert_params[14]) == 4096
    assert connection.committed is True


def test_delete_chunks_by_document_scopes_to_document_and_owner(monkeypatch):
    executed = []

    class FakeCursor:
        def execute(self, sql, params=None):
            executed.append((str(sql), params))

    connection = FakeConnection(FakeCursor())
    monkeypatch.setattr(vector_store, "get_conn", lambda: connection)
    monkeypatch.setattr(vector_store, "release_conn", lambda _conn: None)

    document_id = str(uuid.uuid4())
    vector_store.delete_chunks_by_document(document_id, "user-1")

    delete_sql, delete_params = executed[0]
    assert "document_id = %s AND owner_user_id = %s" in delete_sql
    assert delete_params == (document_id, "user-1")
    assert connection.committed is True


def test_replace_chunks_for_document_atomic_deletes_inserts_and_updates_document(monkeypatch):
    executed = []

    class FakeCursor:
        def execute(self, sql, params=None):
            executed.append((str(sql), params))

        def fetchone(self):
            return ("doc-1",)

    connection = FakeConnection(FakeCursor())
    monkeypatch.setattr(vector_store, "get_conn", lambda: connection)
    monkeypatch.setattr(vector_store, "release_conn", lambda _conn: None)

    replaced = vector_store.replace_chunks_for_document_atomic(
        [
            {
                "chunk_index": 0,
                "content": "Section: Statement\nMetric: Revenue\nValues: 1,000",
                "page_number": 1,
                "source_type": "table",
                "table_index": 2,
                "section_heading": "Statement",
                "embedding": [0.01] * settings.EMBEDDING_DIMENSION,
            }
        ],
        filename="report.pdf",
        document_id="11111111-1111-1111-1111-111111111111",
        owner_user_id="owner-1",
        total_pages=12,
    )

    assert replaced == 1
    assert "DELETE FROM embeddings" in executed[0][0]
    assert "INSERT INTO embeddings" in executed[1][0]
    assert "UPDATE documents" in executed[2][0]
    assert executed[2][1] == (
        12,
        1,
        "11111111-1111-1111-1111-111111111111",
        "owner-1",
    )
    assert connection.committed is True
    assert connection.rolled_back is False


def test_replace_chunks_for_document_atomic_rolls_back_on_db_failure(monkeypatch):
    class FakeCursor:
        def execute(self, sql, params=None):
            if "UPDATE documents" in str(sql):
                raise RuntimeError("db failed")

    connection = FakeConnection(FakeCursor())
    monkeypatch.setattr(vector_store, "get_conn", lambda: connection)
    monkeypatch.setattr(vector_store, "release_conn", lambda _conn: None)

    with pytest.raises(RuntimeError, match="db failed"):
        vector_store.replace_chunks_for_document_atomic(
            [
                {
                    "chunk_index": 0,
                    "content": "Revenue",
                    "embedding": [0.01] * settings.EMBEDDING_DIMENSION,
                }
            ],
            filename="report.pdf",
            document_id="11111111-1111-1111-1111-111111111111",
            owner_user_id="owner-1",
            total_pages=12,
        )

    assert connection.committed is False
    assert connection.rolled_back is True


def test_get_chunk_records_by_document_returns_azure_di_source_metadata(monkeypatch):
    class FakeCursor:
        def execute(self, sql, params=None):
            self.sql = str(sql)
            self.params = params

        def fetchall(self):
            return [
                (
                    0,
                    "Revenue was $10 million.",
                    1,
                    15,
                    39,
                    "table",
                    4,
                    "Statement of Profit or Loss",
                    8,
                    8,
                    [{"line_index": 8, "text": "Revenue was $10 million."}],
                ),
                (
                    1,
                    "Net income was $2 million.",
                    2,
                    80,
                    106,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                ),
            ]

    cursor = FakeCursor()
    monkeypatch.setattr(vector_store, "get_conn", lambda: FakeConnection(cursor))
    monkeypatch.setattr(vector_store, "release_conn", lambda _conn: None)

    records = vector_store.get_chunk_records_by_document(
        "11111111-1111-1111-1111-111111111111",
        "user-1",
    )

    assert "ORDER BY chunk_index ASC" in cursor.sql
    assert cursor.params == (
        "11111111-1111-1111-1111-111111111111",
        "user-1",
    )
    assert records == [
        {
            "chunk_index": 0,
            "content": "Revenue was $10 million.",
            "page_number": 1,
            "char_start": 15,
            "char_end": 39,
            "source_type": "table",
            "table_index": 4,
            "section_heading": "Statement of Profit or Loss",
            "line_start_index": 8,
            "line_end_index": 8,
            "line_spans": [{"line_index": 8, "text": "Revenue was $10 million."}],
        },
        {
            "chunk_index": 1,
            "content": "Net income was $2 million.",
            "page_number": 2,
            "char_start": 80,
            "char_end": 106,
            "source_type": None,
            "table_index": None,
            "section_heading": None,
            "line_start_index": None,
            "line_end_index": None,
            "line_spans": None,
        },
    ]


def test_vector_retrieval_returns_ranked_plain_text_source_metadata(monkeypatch):
    class FakeCursor:
        def execute(self, sql, params=None):
            self.sql = str(sql)
            self.params = params

        def fetchall(self):
            return [
                (
                    11,
                    "report.pdf",
                    "11111111-1111-1111-1111-111111111111",
                    "user-1",
                    3,
                    2,
                    120,
                    180,
                    "table",
                    4,
                    "Statement of Profit or Loss",
                    "Vector-matched revenue context.",
                    0.25,
                )
            ]

    cursor = FakeCursor()
    monkeypatch.setattr(vector_store, "get_conn", lambda: FakeConnection(cursor))
    monkeypatch.setattr(vector_store, "release_conn", lambda _conn: None)

    results = vector_store.search_vector_chunk_records(
        query_embedding=[0.01] * settings.EMBEDDING_DIMENSION,
        filename="report.pdf",
        top_k=1,
        owner_user_id="user-1",
    )

    assert "ORDER BY embedding <=> %s::vector" in cursor.sql
    assert "documents.status = 'indexed'" in cursor.sql
    assert len(cursor.params[0]) == settings.EMBEDDING_DIMENSION
    assert cursor.params[1] == "report.pdf"
    assert cursor.params[2] == "user-1"
    assert len(cursor.params[3]) == settings.EMBEDDING_DIMENSION
    assert cursor.params[4] == 1
    assert results == [
        {
            "id": 11,
            "filename": "report.pdf",
            "document_id": "11111111-1111-1111-1111-111111111111",
            "owner_user_id": "user-1",
            "chunk_index": 3,
            "page_number": 2,
            "char_start": 120,
            "char_end": 180,
            "source_type": "table",
            "table_index": 4,
            "section_heading": "Statement of Profit or Loss",
            "content": "Vector-matched revenue context.",
            "vector_distance": 0.25,
            "vector_score": 0.8,
            "vector_rank": 1,
        }
    ]


def test_keyword_retrieval_scores_bm25_and_returns_plain_text_source_metadata(monkeypatch):
    class FakeCursor:
        def execute(self, sql, params=None):
            self.sql = str(sql)
            self.params = params

        def fetchall(self):
            return [
                (
                    1,
                    "report.pdf",
                    "11111111-1111-1111-1111-111111111111",
                    "user-1",
                    0,
                    1,
                    0,
                    60,
                    "table",
                    1,
                    "Statement of Comprehensive Income",
                    "Revenue revenue revenue increased.",
                ),
                (
                    2,
                    "report.pdf",
                    "11111111-1111-1111-1111-111111111111",
                    "user-1",
                    1,
                    1,
                    61,
                    120,
                    None,
                    None,
                    None,
                    "Administrative expenses increased.",
                ),
            ]

    cursor = FakeCursor()
    monkeypatch.setattr(vector_store, "get_conn", lambda: FakeConnection(cursor))
    monkeypatch.setattr(vector_store, "release_conn", lambda _conn: None)

    results = vector_store.search_keyword_chunk_records(
        query="revenue",
        filename="report.pdf",
        top_k=2,
        owner_user_id="user-1",
    )

    assert "ORDER BY chunk_index ASC" in cursor.sql
    assert "documents.status = 'indexed'" in cursor.sql
    assert cursor.params == ["report.pdf", "user-1"]
    assert len(results) == 1
    assert results[0]["id"] == 1
    assert results[0]["keyword_rank"] == 1
    assert results[0]["keyword_score"] > 0
    assert results[0]["page_number"] == 1
    assert results[0]["source_type"] == "table"
    assert results[0]["table_index"] == 1
    assert results[0]["section_heading"] == "Statement of Comprehensive Income"


def test_hybrid_ranking_combines_vector_and_keyword_signals(monkeypatch):
    vector_only = {
        "id": 1,
        "filename": "report.pdf",
        "document_id": "doc-1",
        "owner_user_id": "user-1",
        "chunk_index": 0,
        "page_number": 1,
        "char_start": 0,
        "char_end": 20,
        "content": "Vector result.",
        "vector_rank": 1,
        "vector_score": 0.9,
    }
    both_signals = {
        "id": 2,
        "filename": "report.pdf",
        "document_id": "doc-1",
        "owner_user_id": "user-1",
        "chunk_index": 1,
        "page_number": 1,
        "char_start": 21,
        "char_end": 45,
        "content": "Revenue keyword result.",
        "vector_rank": 2,
        "vector_score": 0.8,
    }

    monkeypatch.setattr(
        vector_store,
        "search_vector_chunk_records",
        lambda **_kwargs: [vector_only, both_signals],
    )
    monkeypatch.setattr(
        vector_store,
        "search_keyword_chunk_records",
        lambda **_kwargs: [
            {
                **both_signals,
                "keyword_rank": 1,
                "keyword_score": 1.7,
            }
        ],
    )

    results = vector_store.search_hybrid_chunk_records(
        query="revenue",
        query_embedding=[0.01] * settings.EMBEDDING_DIMENSION,
        filename="report.pdf",
        top_k=2,
        owner_user_id="user-1",
    )

    assert [result["id"] for result in results] == [2, 1]
    assert results[0]["hybrid_score"] > results[1]["hybrid_score"]
    assert results[0]["vector_rank"] == 2
    assert results[0]["keyword_rank"] == 1


def test_hybrid_ranking_boosts_metric_table_signal_from_plain_text(monkeypatch):
    generic_vector_match = {
        "id": 1,
        "filename": "report.pdf",
        "document_id": "doc-1",
        "owner_user_id": "user-1",
        "chunk_index": 0,
        "page_number": 1,
        "char_start": 0,
        "char_end": 80,
        "content": "The annual report contains several financial tables.",
        "vector_rank": 1,
        "vector_score": 0.9,
    }
    metric_text_match = {
        "id": 2,
        "filename": "report.pdf",
        "document_id": "doc-1",
        "owner_user_id": "user-1",
        "chunk_index": 4,
        "page_number": 3,
        "char_start": 200,
        "char_end": 260,
        "content": "Diluted earnings per share    3.45    3.10",
        "vector_rank": 2,
        "vector_score": 0.7,
    }

    monkeypatch.setattr(
        vector_store,
        "search_vector_chunk_records",
        lambda **_kwargs: [generic_vector_match, metric_text_match],
    )
    monkeypatch.setattr(
        vector_store,
        "search_keyword_chunk_records",
        lambda **_kwargs: [],
    )

    results = vector_store.search_hybrid_chunk_records(
        query="What was EPS?",
        query_embedding=[0.01] * settings.EMBEDDING_DIMENSION,
        filename="report.pdf",
        top_k=2,
        owner_user_id="user-1",
    )

    assert [result["id"] for result in results] == [2, 1]
    assert results[0]["content_signal_score"] > 0
    assert results[0]["hybrid_score"] > results[1]["hybrid_score"]


def test_hybrid_context_chunks_include_plain_text_source_metadata(monkeypatch):
    monkeypatch.setattr(
        vector_store,
        "search_hybrid_chunk_records",
        lambda **_kwargs: [
            {
                "id": 1,
                "filename": "report.pdf",
                "document_id": "doc-1",
                "owner_user_id": "user-1",
                "chunk_index": 4,
                "page_number": 3,
                "char_start": 200,
                "char_end": 260,
                "content": "Revenue was $10 million.",
                "hybrid_score": 1.0,
            }
        ],
    )

    chunks = vector_store.search_hybrid_chunks(
        query="revenue",
        query_embedding=[0.01] * settings.EMBEDDING_DIMENSION,
        filename="report.pdf",
        owner_user_id="user-1",
    )

    assert chunks == [
        "[Source: document_id=doc-1, filename=report.pdf, page=3, chunk=4, chars=200-260]\n"
        "Revenue was $10 million."
    ]
