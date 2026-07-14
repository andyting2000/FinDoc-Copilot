from psycopg2.extras import Json

from app.db.connection import get_conn, release_conn


EXTRACTION_COLUMNS = """
    document_id::text,
    owner_user_id,
    status,
    data,
    error_message,
    created_at,
    updated_at
"""


def create_extractions_table():
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS financial_extractions (
                document_id   UUID NOT NULL,
                owner_user_id TEXT NOT NULL,
                status        TEXT NOT NULL,
                data          JSONB,
                error_message TEXT,
                created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                PRIMARY KEY (document_id, owner_user_id),
                CHECK (status IN ('succeeded', 'partial', 'failed'))
            );
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_financial_extractions_owner_updated
            ON financial_extractions (owner_user_id, updated_at DESC);
        """)
        conn.commit()
    finally:
        release_conn(conn)


def get_extraction(document_id: str, owner_user_id: str) -> dict | None:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
            SELECT {EXTRACTION_COLUMNS}
            FROM financial_extractions
            WHERE document_id = %s AND owner_user_id = %s
            """,
            (document_id, owner_user_id),
        )
        return _row_to_extraction(cur.fetchone())
    finally:
        release_conn(conn)


def upsert_extraction(
    document_id: str,
    owner_user_id: str,
    status: str,
    data: dict | None,
    error_message: str | None = None,
) -> dict:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
            INSERT INTO financial_extractions (
                document_id,
                owner_user_id,
                status,
                data,
                error_message
            )
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (document_id, owner_user_id)
            DO UPDATE SET
                status = EXCLUDED.status,
                data = EXCLUDED.data,
                error_message = EXCLUDED.error_message,
                updated_at = NOW()
            RETURNING {EXTRACTION_COLUMNS}
            """,
            (document_id, owner_user_id, status, Json(data) if data is not None else None, error_message),
        )
        row = cur.fetchone()
        conn.commit()
        return _row_to_extraction(row)
    finally:
        release_conn(conn)


def delete_extraction(document_id: str, owner_user_id: str):
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            "DELETE FROM financial_extractions WHERE document_id = %s AND owner_user_id = %s",
            (document_id, owner_user_id),
        )
        conn.commit()
    finally:
        release_conn(conn)


def delete_extractions_by_owner(owner_user_id: str):
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            "DELETE FROM financial_extractions WHERE owner_user_id = %s",
            (owner_user_id,),
        )
        conn.commit()
    finally:
        release_conn(conn)


def _row_to_extraction(row) -> dict | None:
    if row is None:
        return None
    return {
        "document_id": row[0],
        "owner_user_id": row[1],
        "status": row[2],
        "data": row[3],
        "error_message": row[4],
        "created_at": row[5],
        "updated_at": row[6],
    }
