import psycopg2
from psycopg2 import pool
from pgvector.psycopg2 import register_vector
from app.core.config import settings

_pool: pool.SimpleConnectionPool | None = None


def get_pool() -> pool.SimpleConnectionPool:
    global _pool
    if _pool is None:
        _pool = psycopg2.pool.SimpleConnectionPool(
            minconn=1,
            maxconn=10,
            dsn=settings.POSTGRES_URL
        )
    return _pool


def get_conn():
    conn = get_pool().getconn()
    register_vector(conn)
    return conn


def release_conn(conn):
    if _pool is not None:
        _pool.putconn(conn)


def close_pool():
    global _pool
    if _pool is not None:
        _pool.closeall()
        _pool = None
