"""asyncpg pool with pgvector codecs, plus pgvector index helpers."""

from __future__ import annotations

import logging

import asyncpg
from pgvector.asyncpg import register_vector

log = logging.getLogger(__name__)

_pool: asyncpg.Pool | None = None

HNSW_MAX_DIM = 4000  # pgvector limit for halfvec HNSW


async def _init_conn(conn: asyncpg.Connection) -> None:
    await register_vector(conn)  # vector, halfvec, sparsevec ↔ numpy / lists


async def connect(dsn: str, min_size: int = 1, max_size: int = 10) -> asyncpg.Pool:
    global _pool
    if _pool is None:
        _pool = await asyncpg.create_pool(dsn, min_size=min_size, max_size=max_size, init=_init_conn)
    return _pool


def pool() -> asyncpg.Pool:
    if _pool is None:
        raise RuntimeError("database pool not initialised; call app.store.db.connect() first")
    return _pool


async def close() -> None:
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


def hnsw_index_name(dim: int) -> str:
    return f"chunks_embedding_hnsw_{dim}"


def _check_dim(dim: int) -> int:
    dim = int(dim)
    if not 1 <= dim <= HNSW_MAX_DIM:
        raise ValueError(f"embedding dimension {dim} outside 1..{HNSW_MAX_DIM}")
    return dim


async def ensure_hnsw_index(conn: asyncpg.Connection, dim: int) -> None:
    """Partial HNSW index for one dimension. The query must ORDER BY the *same expression*
    (`embedding::halfvec(dim) <=> $q::halfvec(dim)`) with `WHERE dim = <dim>`, or the planner
    falls back to a sequential scan (the bug WeKnora migration 000059 fixed)."""
    dim = _check_dim(dim)
    await conn.execute(
        f"CREATE INDEX IF NOT EXISTS {hnsw_index_name(dim)} ON chunks "
        f"USING hnsw ((embedding::halfvec({dim})) halfvec_cosine_ops) "
        f"WITH (m = 16, ef_construction = 64) WHERE dim = {dim}"
    )


async def indexed_dimensions() -> list[int]:
    """Embedding dimensions currently bound to knowledge bases."""
    rows = await pool().fetch(
        "SELECT DISTINCT embedding_dim FROM knowledge_bases WHERE embedding_dim IS NOT NULL ORDER BY 1"
    )
    return [r[0] for r in rows]


async def pgvector_version() -> str | None:
    return await pool().fetchval("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
