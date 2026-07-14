from app.db.connection import get_conn, release_conn


USER_COLUMNS = """
    user_id,
    username,
    password_hash,
    created_at
"""


def create_users_table():
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS app_users (
                user_id       TEXT PRIMARY KEY,
                username      TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                CHECK (char_length(username) BETWEEN 5 AND 254),
                CHECK (char_length(password_hash) > 0)
            );
        """)
        cur.execute(
            "ALTER TABLE app_users DROP CONSTRAINT IF EXISTS app_users_username_check;"
        )
        cur.execute("""
            ALTER TABLE app_users
            ADD CONSTRAINT app_users_username_check
            CHECK (char_length(username) BETWEEN 5 AND 254);
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_app_users_username
            ON app_users (username);
        """)
        conn.commit()
    finally:
        release_conn(conn)


def get_user_by_username(username: str) -> dict | None:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
            SELECT {USER_COLUMNS}
            FROM app_users
            WHERE username = %s
            """,
            (username,),
        )
        return _row_to_user(cur.fetchone())
    finally:
        release_conn(conn)


def get_user_by_user_id(user_id: str) -> dict | None:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
            SELECT {USER_COLUMNS}
            FROM app_users
            WHERE user_id = %s
            """,
            (user_id,),
        )
        return _row_to_user(cur.fetchone())
    finally:
        release_conn(conn)


def list_users() -> list[dict]:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
            SELECT {USER_COLUMNS}
            FROM app_users
            ORDER BY created_at DESC
            """
        )
        return [_row_to_user(row) for row in cur.fetchall()]
    finally:
        release_conn(conn)


def create_user(user_id: str, username: str, password_hash: str) -> dict | None:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
            INSERT INTO app_users (user_id, username, password_hash)
            VALUES (%s, %s, %s)
            ON CONFLICT (username) DO NOTHING
            RETURNING {USER_COLUMNS}
            """,
            (user_id, username, password_hash),
        )
        row = cur.fetchone()
        conn.commit()
        return _row_to_user(row)
    finally:
        release_conn(conn)


def delete_user_by_user_id(user_id: str) -> bool:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            "DELETE FROM app_users WHERE user_id = %s",
            (user_id,),
        )
        deleted = cur.rowcount > 0
        conn.commit()
        return deleted
    finally:
        release_conn(conn)


def update_user_password_hash(user_id: str, password_hash: str) -> bool:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            UPDATE app_users
            SET password_hash = %s
            WHERE user_id = %s
            """,
            (password_hash, user_id),
        )
        updated = cur.rowcount > 0
        conn.commit()
        return updated
    finally:
        release_conn(conn)


def _row_to_user(row) -> dict | None:
    if row is None:
        return None

    return {
        "user_id": row[0],
        "username": row[1],
        "password_hash": row[2],
        "created_at": row[3],
    }
