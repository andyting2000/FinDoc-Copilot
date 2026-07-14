import math
import re

from psycopg2.extras import Json

from app.db.connection import get_conn, release_conn
from app.core.config import settings

TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60
VECTOR_WEIGHT = 1.0
KEYWORD_WEIGHT = 1.0
CONTENT_SIGNAL_WEIGHT = 0.02
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "me",
    "much",
    "of",
    "on",
    "or",
    "show",
    "tell",
    "the",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "with",
}
FINANCIAL_CONCEPT_PATTERNS = {
    "revenue": (
        r"\brevenue\b",
        r"\brevenues\b",
        r"\bnet sales\b",
        r"\bsales\b",
    ),
    "net_income": (
        r"\bnet income\b",
        r"\bnet earnings\b",
        r"\bnet profit\b",
    ),
    "operating_income": (
        r"\boperating income\b",
        r"\bincome from operations\b",
    ),
    "total_assets": (
        r"\btotal assets\b",
        r"\bassets\b",
    ),
    "total_liabilities": (
        r"\btotal liabilities\b",
        r"\bliabilities\b",
    ),
    "cash": (
        r"\bcash and cash equivalents\b",
        r"\bcash equivalents\b",
        r"\bcash\b",
    ),
    "equity": (
        r"\bshareholders'? equity\b",
        r"\bstockholders'? equity\b",
        r"\btotal equity\b",
        r"\bequity\b",
    ),
    "earnings_per_share": (
        r"\bearnings per share\b",
        r"\bdiluted earnings per share\b",
        r"\bbasic earnings per share\b",
        r"\beps\b",
    ),
}
NUMERIC_VALUE_RE = re.compile(r"[$€£]?\s*\(?-?\d[\d,]*(?:\.\d+)?\)?")


def create_table():
    embedding_dimension = int(settings.embedding_dimension)
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS embeddings (
                id           SERIAL PRIMARY KEY,
                filename     TEXT    NOT NULL,
                chunk_index  INTEGER NOT NULL,
                page_number  INTEGER,
                char_start   INTEGER,
                char_end     INTEGER,
                content      TEXT    NOT NULL,
                embedding    vector({embedding_dimension})
            );
        """)
        cur.execute("""
            SELECT atttypmod
            FROM pg_attribute
            WHERE attrelid = 'embeddings'::regclass
              AND attname = 'embedding'
              AND NOT attisdropped;
        """)
        current_dimension = cur.fetchone()[0]
        if current_dimension != embedding_dimension:
            cur.execute("SELECT COUNT(*) FROM embeddings;")
            row_count = cur.fetchone()[0]
            if row_count:
                raise RuntimeError(
                    f"Existing embeddings table uses vector({current_dimension}), but "
                    f"EMBEDDING_DIM is {embedding_dimension}. Delete and reindex "
                    "stored embeddings after changing EMBEDDING_MODEL_ID."
                )
            cur.execute(
                f"ALTER TABLE embeddings ALTER COLUMN embedding TYPE vector({embedding_dimension});"
            )
        cur.execute("ALTER TABLE embeddings ADD COLUMN IF NOT EXISTS document_id UUID;")
        cur.execute("ALTER TABLE embeddings ADD COLUMN IF NOT EXISTS owner_user_id TEXT;")
        cur.execute("ALTER TABLE embeddings ADD COLUMN IF NOT EXISTS page_number INTEGER;")
        cur.execute("ALTER TABLE embeddings ADD COLUMN IF NOT EXISTS char_start INTEGER;")
        cur.execute("ALTER TABLE embeddings ADD COLUMN IF NOT EXISTS char_end INTEGER;")
        cur.execute("ALTER TABLE embeddings ADD COLUMN IF NOT EXISTS source_type TEXT;")
        cur.execute("ALTER TABLE embeddings ADD COLUMN IF NOT EXISTS table_index INTEGER;")
        cur.execute("ALTER TABLE embeddings ADD COLUMN IF NOT EXISTS section_heading TEXT;")
        cur.execute("ALTER TABLE embeddings ADD COLUMN IF NOT EXISTS line_start_index INTEGER;")
        cur.execute("ALTER TABLE embeddings ADD COLUMN IF NOT EXISTS line_end_index INTEGER;")
        cur.execute("ALTER TABLE embeddings ADD COLUMN IF NOT EXISTS line_spans JSONB;")
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_embeddings_document_owner
            ON embeddings (document_id, owner_user_id);
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_embeddings_owner_filename
            ON embeddings (owner_user_id, filename);
        """)
        conn.commit()
    finally:
        release_conn(conn)


def store_chunks(
    chunks: list[dict],
    filename: str,
    document_id: str | None = None,
    owner_user_id: str | None = None,
):
    conn = get_conn()
    try:
        cur = conn.cursor()
        for chunk in chunks:
            _validate_embedding_dimension(chunk["embedding"])
            _insert_chunk(cur, chunk, filename, document_id, owner_user_id)
        conn.commit()
    finally:
        release_conn(conn)


def replace_chunks_for_document_atomic(
    chunks: list[dict],
    filename: str,
    document_id: str,
    owner_user_id: str,
    total_pages: int,
) -> int:
    for chunk in chunks:
        _validate_embedding_dimension(chunk["embedding"])

    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            "DELETE FROM embeddings WHERE document_id = %s AND owner_user_id = %s",
            (document_id, owner_user_id),
        )
        for chunk in chunks:
            _insert_chunk(cur, chunk, filename, document_id, owner_user_id)
        cur.execute(
            """
            UPDATE documents
            SET total_pages = %s,
                chunks_stored = %s,
                status = 'indexed',
                error_message = NULL,
                updated_at = NOW()
            WHERE document_id = %s
              AND owner_user_id = %s
            RETURNING document_id
            """,
            (total_pages, len(chunks), document_id, owner_user_id),
        )
        if cur.fetchone() is None:
            raise RuntimeError(
                f"Document not found for owner-scoped replacement: {document_id}"
            )
        conn.commit()
        return len(chunks)
    except Exception:
        conn.rollback()
        raise
    finally:
        release_conn(conn)


def _insert_chunk(
    cur,
    chunk: dict,
    filename: str,
    document_id: str | None,
    owner_user_id: str | None,
) -> None:
    cur.execute(
        """
        INSERT INTO embeddings (
            filename,
            document_id,
            owner_user_id,
            chunk_index,
            page_number,
            char_start,
            char_end,
            source_type,
            table_index,
            section_heading,
            line_start_index,
            line_end_index,
            line_spans,
            content,
            embedding
        )
        VALUES (
            %s, %s, %s, %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s, %s, %s
        )
        """,
        (
            filename,
            document_id,
            owner_user_id,
            chunk["chunk_index"],
            chunk.get("page_number"),
            chunk.get("char_start"),
            chunk.get("char_end"),
            chunk.get("source_type"),
            chunk.get("table_index"),
            chunk.get("section_heading"),
            chunk.get("line_start_index"),
            chunk.get("line_end_index"),
            Json(chunk["line_spans"]) if chunk.get("line_spans") is not None else None,
            chunk["content"],
            chunk["embedding"],
        ),
    )


def search_similar_chunks(
    query_embedding: list[float],
    filename: str = "",
    top_k: int = 5,
    owner_user_id: str | None = None,
    document_id: str | None = None,
) -> list[str]:
    return [
        result["content"]
        for result in search_vector_chunk_records(
            query_embedding=query_embedding,
            filename=filename,
            top_k=top_k,
            owner_user_id=owner_user_id,
            document_id=document_id,
        )
    ]


def search_hybrid_chunk_records(
    query: str,
    query_embedding: list[float],
    filename: str = "",
    top_k: int = 5,
    owner_user_id: str | None = None,
    document_id: str | None = None,
) -> list[dict]:
    vector_results = search_vector_chunk_records(
        query_embedding=query_embedding,
        filename=filename,
        top_k=max(top_k * 4, top_k),
        owner_user_id=owner_user_id,
        document_id=document_id,
    )
    keyword_results = search_keyword_chunk_records(
        query=query,
        filename=filename,
        top_k=max(top_k * 4, top_k),
        owner_user_id=owner_user_id,
        document_id=document_id,
    )
    return _merge_hybrid_results(vector_results, keyword_results, top_k=top_k, query=query)


def search_hybrid_chunks(
    query: str,
    query_embedding: list[float],
    filename: str = "",
    top_k: int = 5,
    owner_user_id: str | None = None,
    document_id: str | None = None,
) -> list[str]:
    return [
        format_context_chunk(result)
        for result in search_hybrid_chunk_records(
            query=query,
            query_embedding=query_embedding,
            filename=filename,
            top_k=top_k,
            owner_user_id=owner_user_id,
            document_id=document_id,
        )
    ]


def search_vector_chunk_records(
    query_embedding: list[float],
    filename: str = "",
    top_k: int = 5,
    owner_user_id: str | None = None,
    document_id: str | None = None,
) -> list[dict]:
    conn = get_conn()
    try:
        cur = conn.cursor()
        where_clause, scope_params = _scope_where_clause(filename, owner_user_id, document_id)

        if not where_clause:
            return []

        params = [query_embedding, *scope_params, query_embedding, top_k]
        cur.execute(
            f"""
            SELECT
                id,
                filename,
                document_id::text,
                owner_user_id,
                chunk_index,
                page_number,
                char_start,
                char_end,
                source_type,
                table_index,
                section_heading,
                content,
                embedding <=> %s::vector AS vector_distance
            FROM embeddings
            WHERE {where_clause}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            params
        )
        return [
            _row_to_chunk_record(row, vector_rank=index + 1)
            for index, row in enumerate(cur.fetchall())
        ]
    finally:
        release_conn(conn)


def search_keyword_chunk_records(
    query: str,
    filename: str = "",
    top_k: int = 5,
    owner_user_id: str | None = None,
    document_id: str | None = None,
) -> list[dict]:
    query_terms = _tokenize(query)
    if not query_terms:
        return []

    conn = get_conn()
    try:
        cur = conn.cursor()
        where_clause, params = _scope_where_clause(filename, owner_user_id, document_id)
        if not where_clause:
            return []

        cur.execute(
            f"""
            SELECT
                id,
                filename,
                document_id::text,
                owner_user_id,
                chunk_index,
                page_number,
                char_start,
                char_end,
                source_type,
                table_index,
                section_heading,
                content
            FROM embeddings
            WHERE {where_clause}
            ORDER BY chunk_index ASC
            """,
            params,
        )
        records = [
            _row_to_chunk_record(row)
            for row in cur.fetchall()
        ]
    finally:
        release_conn(conn)

    scored = _score_bm25(query_terms, records)
    return scored[:top_k]


def _scope_where_clause(
    filename: str = "",
    owner_user_id: str | None = None,
    document_id: str | None = None,
) -> tuple[str, list]:
    where_parts = [
        """
        EXISTS (
            SELECT 1
            FROM documents
            WHERE documents.document_id = embeddings.document_id
              AND documents.owner_user_id = embeddings.owner_user_id
              AND documents.status = 'indexed'
        )
        """
    ]
    params = []

    if document_id:
        where_parts.append("document_id = %s")
        params.append(document_id)
    elif filename:
        where_parts.append("filename = %s")
        params.append(filename)

    if owner_user_id:
        where_parts.append("owner_user_id = %s")
        params.append(owner_user_id)

    return " AND ".join(where_parts), params


def _row_to_chunk_record(row, vector_rank: int | None = None) -> dict:
    record = {
        "id": row[0],
        "filename": row[1],
        "document_id": row[2],
        "owner_user_id": row[3],
        "chunk_index": row[4],
        "page_number": row[5],
        "char_start": row[6],
        "char_end": row[7],
        "source_type": row[8],
        "table_index": row[9],
        "section_heading": row[10],
        "content": row[11],
    }
    vector_distance_index = 12
    if len(row) > vector_distance_index:
        vector_distance = float(row[vector_distance_index])
        record["vector_distance"] = vector_distance
        record["vector_score"] = 1 / (1 + vector_distance)
    if vector_rank is not None:
        record["vector_rank"] = vector_rank
    return record


def _tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


def _meaningful_terms(text: str) -> list[str]:
    return [
        token
        for token in _tokenize(text)
        if token not in STOPWORDS
    ]


def _financial_concepts(text: str) -> set[str]:
    lowered = text.lower()
    concepts = set()
    for concept, patterns in FINANCIAL_CONCEPT_PATTERNS.items():
        if any(re.search(pattern, lowered) for pattern in patterns):
            concepts.add(concept)
    return concepts


def _score_bm25(query_terms: list[str], records: list[dict]) -> list[dict]:
    if not records:
        return []

    document_terms = [_tokenize(record["content"]) for record in records]
    document_lengths = [len(terms) for terms in document_terms]
    average_length = sum(document_lengths) / len(document_lengths) if document_lengths else 0
    document_frequency = {
        term: sum(1 for terms in document_terms if term in set(terms))
        for term in set(query_terms)
    }

    scored = []
    for record, terms, document_length in zip(records, document_terms, document_lengths):
        if not terms:
            continue
        term_counts = {term: terms.count(term) for term in set(query_terms)}
        score = 0.0
        for term in query_terms:
            frequency = term_counts.get(term, 0)
            if frequency == 0:
                continue
            idf = math.log(1 + (len(records) - document_frequency[term] + 0.5) / (document_frequency[term] + 0.5))
            denominator = frequency + BM25_K1 * (
                1 - BM25_B + BM25_B * (document_length / average_length)
            )
            score += idf * ((frequency * (BM25_K1 + 1)) / denominator)
        if score > 0:
            scored.append({**record, "keyword_score": score})

    scored.sort(
        key=lambda record: (
            -record["keyword_score"],
            record["filename"],
            record["chunk_index"],
        )
    )
    for index, record in enumerate(scored):
        record["keyword_rank"] = index + 1
    return scored


def _merge_hybrid_results(
    vector_results: list[dict],
    keyword_results: list[dict],
    top_k: int,
    query: str = "",
) -> list[dict]:
    merged = {}
    for result in vector_results:
        merged[result["id"]] = dict(result)
    for result in keyword_results:
        existing = merged.setdefault(result["id"], dict(result))
        existing.update(
            {
                "keyword_rank": result.get("keyword_rank"),
                "keyword_score": result.get("keyword_score"),
            }
        )

    for result in merged.values():
        vector_rank = result.get("vector_rank")
        keyword_rank = result.get("keyword_rank")
        vector_score = VECTOR_WEIGHT / (RRF_K + vector_rank) if vector_rank else 0
        keyword_score = KEYWORD_WEIGHT / (RRF_K + keyword_rank) if keyword_rank else 0
        content_signal_score = _content_signal_score(query, result.get("content", ""))
        result["content_signal_score"] = content_signal_score
        result["hybrid_score"] = vector_score + keyword_score + content_signal_score

    ranked = sorted(
        merged.values(),
        key=lambda result: (
            -result["hybrid_score"],
            result.get("vector_rank") or 10**9,
            result.get("keyword_rank") or 10**9,
            result["filename"],
            result["chunk_index"],
        ),
    )
    return ranked[:top_k]


def format_context_chunk(result: dict) -> str:
    source_parts = [f"document_id={result.get('document_id') or 'unknown'}"]
    if result.get("filename"):
        source_parts.append(f"filename={result['filename']}")
    if result.get("page_number") is not None:
        source_parts.append(f"page={result['page_number']}")
    source_parts.append(f"chunk={result['chunk_index']}")
    if result.get("char_start") is not None and result.get("char_end") is not None:
        source_parts.append(f"chars={result['char_start']}-{result['char_end']}")
    return f"[Source: {', '.join(source_parts)}]\n{result['content']}"


def _content_signal_score(query: str, content: str) -> float:
    if not query or not content:
        return 0.0

    query_terms = set(_meaningful_terms(query))
    content_terms = set(_meaningful_terms(content))
    term_overlap = query_terms & content_terms
    term_score = (
        len(term_overlap) / len(query_terms)
        if query_terms
        else 0.0
    )

    query_concepts = _financial_concepts(query)
    content_concepts = _financial_concepts(content)
    concept_overlap = query_concepts & content_concepts
    concept_score = 1.0 if concept_overlap else 0.0
    table_metric_score = (
        0.5
        if concept_overlap and NUMERIC_VALUE_RE.search(content)
        else 0.0
    )
    return CONTENT_SIGNAL_WEIGHT * min(
        1.0,
        (0.6 * concept_score) + (0.3 * term_score) + (0.1 * table_metric_score),
    )


def delete_chunks_by_filename(filename: str):
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            "DELETE FROM embeddings WHERE filename = %s",
            (filename,)
        )
        conn.commit()
    finally:
        release_conn(conn)


def delete_chunks_by_document(document_id: str, owner_user_id: str | None = None):
    conn = get_conn()
    try:
        cur = conn.cursor()
        if owner_user_id:
            cur.execute(
                "DELETE FROM embeddings WHERE document_id = %s AND owner_user_id = %s",
                (document_id, owner_user_id),
            )
        else:
            cur.execute(
                "DELETE FROM embeddings WHERE document_id = %s",
                (document_id,),
            )
        conn.commit()
    finally:
        release_conn(conn)


def delete_chunks_by_owner(owner_user_id: str):
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            "DELETE FROM embeddings WHERE owner_user_id = %s",
            (owner_user_id,),
        )
        conn.commit()
    finally:
        release_conn(conn)


def get_chunks_by_document(document_id: str, owner_user_id: str) -> list[str]:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT content
            FROM embeddings
            WHERE document_id = %s AND owner_user_id = %s
            ORDER BY chunk_index ASC
            """,
            (document_id, owner_user_id),
        )
        return [row[0] for row in cur.fetchall()]
    finally:
        release_conn(conn)


def count_chunks_by_document(document_id: str, owner_user_id: str) -> int:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT COUNT(*)
            FROM embeddings
            WHERE document_id = %s AND owner_user_id = %s
            """,
            (document_id, owner_user_id),
        )
        row = cur.fetchone()
        return int(row[0]) if row else 0
    finally:
        release_conn(conn)


def get_chunk_records_by_document(document_id: str, owner_user_id: str) -> list[dict]:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT
                chunk_index,
                content,
                page_number,
                char_start,
                char_end,
                source_type,
                table_index,
                section_heading,
                line_start_index,
                line_end_index,
                line_spans
            FROM embeddings
            WHERE document_id = %s AND owner_user_id = %s
            ORDER BY chunk_index ASC
            """,
            (document_id, owner_user_id),
        )
        return [
            {
                "chunk_index": row[0],
                "content": row[1],
                "page_number": row[2],
                "char_start": row[3],
                "char_end": row[4],
                "source_type": row[5],
                "table_index": row[6],
                "section_heading": row[7],
                "line_start_index": row[8],
                "line_end_index": row[9],
                "line_spans": row[10],
            }
            for row in cur.fetchall()
        ]
    finally:
        release_conn(conn)


def list_stored_files() -> list[str]:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT DISTINCT filename FROM embeddings ORDER BY filename"
        )
        rows = cur.fetchall()
        return [row[0] for row in rows]
    finally:
        release_conn(conn)


def _validate_embedding_dimension(embedding: list[float]):
    expected_dimension = int(settings.embedding_dimension)
    actual_dimension = len(embedding)
    if actual_dimension != expected_dimension:
        raise ValueError(
            f"Embedding dimension mismatch: expected {expected_dimension}, got {actual_dimension}. "
            "Reindex documents after changing EMBEDDING_MODEL_ID or EMBEDDING_DIM."
        )
