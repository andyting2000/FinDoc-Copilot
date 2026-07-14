from app.db.connection import get_conn, release_conn


DOCUMENT_COLUMNS = """
    document_id::text,
    owner_user_id,
    original_filename,
    content_hash,
    total_pages,
    chunks_stored,
    status,
    error_message,
    created_at,
    updated_at
"""


def create_documents_table():
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                document_id       UUID PRIMARY KEY,
                owner_user_id     TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                content_hash      TEXT NOT NULL,
                total_pages       INTEGER NOT NULL DEFAULT 0,
                chunks_stored     INTEGER NOT NULL DEFAULT 0,
                status            TEXT NOT NULL,
                error_message     TEXT,
                created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                UNIQUE(owner_user_id, content_hash),
                CHECK (total_pages >= 0),
                CHECK (chunks_stored >= 0),
                CONSTRAINT documents_status_check
                    CHECK (status IN ('queued', 'processing', 'indexed', 'failed'))
            );
        """)
        cur.execute("""
            SELECT pg_get_constraintdef(oid)
            FROM pg_constraint
            WHERE conrelid = 'documents'::regclass
              AND conname = 'documents_status_check';
        """)
        status_constraint = cur.fetchone()
        if status_constraint and "queued" not in status_constraint[0]:
            cur.execute("""
                ALTER TABLE documents
                DROP CONSTRAINT documents_status_check;
            """)
            cur.execute("""
                ALTER TABLE documents
                ADD CONSTRAINT documents_status_check
                CHECK (status IN ('queued', 'processing', 'indexed', 'failed'));
            """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_documents_owner_hash
            ON documents (owner_user_id, content_hash);
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_documents_owner_created
            ON documents (owner_user_id, created_at DESC);
        """)
        conn.commit()
    finally:
        release_conn(conn)


def get_document_by_hash(owner_user_id: str, content_hash: str) -> dict | None:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
            SELECT {DOCUMENT_COLUMNS}
            FROM documents
            WHERE owner_user_id = %s AND content_hash = %s
            """,
            (owner_user_id, content_hash),
        )
        return _row_to_document(cur.fetchone())
    finally:
        release_conn(conn)


def get_document_by_id(document_id: str, owner_user_id: str) -> dict | None:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
            SELECT {DOCUMENT_COLUMNS}
            FROM documents
            WHERE document_id = %s AND owner_user_id = %s
            """,
            (document_id, owner_user_id),
        )
        return _row_to_document(cur.fetchone())
    finally:
        release_conn(conn)


def list_documents(owner_user_id: str) -> list[dict]:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
            SELECT {DOCUMENT_COLUMNS}
            FROM documents
            WHERE owner_user_id = %s
            ORDER BY updated_at DESC
            """,
            (owner_user_id,),
        )
        return [_row_to_document(row) for row in cur.fetchall()]
    finally:
        release_conn(conn)


def count_documents_by_owner(owner_user_id: str) -> int:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT COUNT(*) FROM documents WHERE owner_user_id = %s",
            (owner_user_id,),
        )
        row = cur.fetchone()
        return int(row[0]) if row else 0
    finally:
        release_conn(conn)


def queue_document(
    document_id: str,
    owner_user_id: str,
    filename: str,
    content_hash: str,
    total_pages: int,
) -> dict:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
            INSERT INTO documents (
                document_id,
                owner_user_id,
                original_filename,
                content_hash,
                total_pages,
                chunks_stored,
                status,
                error_message
            )
            VALUES (%s, %s, %s, %s, %s, 0, 'queued', NULL)
            ON CONFLICT (owner_user_id, content_hash)
            DO UPDATE SET
                original_filename = EXCLUDED.original_filename,
                total_pages = EXCLUDED.total_pages,
                chunks_stored = 0,
                status = 'queued',
                error_message = NULL,
                updated_at = NOW()
            RETURNING {DOCUMENT_COLUMNS}
            """,
            (document_id, owner_user_id, filename, content_hash, total_pages),
        )
        row = cur.fetchone()
        conn.commit()
        return _row_to_document(row)
    finally:
        release_conn(conn)


def mark_document_processing(document_id: str, owner_user_id: str) -> dict | None:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
            UPDATE documents
            SET status = 'processing',
                error_message = NULL,
                updated_at = NOW()
            WHERE document_id = %s
              AND owner_user_id = %s
              AND status = 'queued'
            RETURNING {DOCUMENT_COLUMNS}
            """,
            (document_id, owner_user_id),
        )
        row = cur.fetchone()
        conn.commit()
        return _row_to_document(row)
    finally:
        release_conn(conn)


def mark_document_indexed(
    document_id: str,
    owner_user_id: str,
    total_pages: int,
    chunks_stored: int,
) -> dict:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
            UPDATE documents
            SET total_pages = %s,
                chunks_stored = %s,
                status = 'indexed',
                error_message = NULL,
                updated_at = NOW()
            WHERE document_id = %s
              AND owner_user_id = %s
              AND status = 'processing'
            RETURNING {DOCUMENT_COLUMNS}
            """,
            (total_pages, chunks_stored, document_id, owner_user_id),
        )
        row = cur.fetchone()
        conn.commit()
        return _row_to_document(row)
    finally:
        release_conn(conn)


def mark_document_failed(
    document_id: str,
    owner_user_id: str,
    error_message: str,
) -> dict | None:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
            UPDATE documents
            SET status = 'failed',
                error_message = %s,
                updated_at = NOW()
            WHERE document_id = %s AND owner_user_id = %s
            RETURNING {DOCUMENT_COLUMNS}
            """,
            (error_message[:1000], document_id, owner_user_id),
        )
        row = cur.fetchone()
        conn.commit()
        return _row_to_document(row)
    finally:
        release_conn(conn)


def delete_document(document_id: str, owner_user_id: str):
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            "DELETE FROM documents WHERE document_id = %s AND owner_user_id = %s",
            (document_id, owner_user_id),
        )
        conn.commit()
    finally:
        release_conn(conn)


def delete_documents_by_owner(owner_user_id: str):
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            "DELETE FROM documents WHERE owner_user_id = %s",
            (owner_user_id,),
        )
        conn.commit()
    finally:
        release_conn(conn)


def _row_to_document(row) -> dict | None:
    if row is None:
        return None

    return {
        "document_id": row[0],
        "owner_user_id": row[1],
        "filename": row[2],
        "content_hash": row[3],
        "total_pages": row[4],
        "chunks_stored": row[5],
        "status": row[6],
        "error_message": row[7],
        "created_at": row[8],
        "updated_at": row[9],
    }
