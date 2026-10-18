"""Vector search on pgvector, done so the HNSW index is actually used.

- `ORDER BY c.embedding::halfvec(d) <=> $q::halfvec(d)` + `WHERE c.dim = d` — the exact expression of
  the partial index (`ensure_hnsw_index`), otherwise Postgres sequential-scans (WeKnora 000059).
- Per query, inside a transaction: `SET LOCAL hnsw.ef_search = <pool>` and
  `SET LOCAL hnsw.iterative_scan = strict_order`, so a selective `kb_id` filter doesn't starve the
  result (pgvector ≥ 0.8). If the server rejects the settings we carry on without them.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import asdict, dataclass

import asyncpg
from pgvector import HalfVector

from app.api.errors import AppError
from app.store.db import pool

log = logging.getLogger(__name__)


@dataclass
class Hit:
    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    content: str
    start_at: int
    end_at: int
    score: float  # cosine similarity in [-1, 1]

    def as_dict(self) -> dict:
        return asdict(self)


def sort_hits(hits: list[Hit]) -> list[Hit]:
    """Deterministic order (harness rule 7): score desc, then document, chunk index, id."""
    return sorted(hits, key=lambda h: (-round(h.score, 6), h.document_id, h.chunk_index, h.chunk_id))


async def _apply_hnsw_settings(conn: asyncpg.Connection, ef_search: int) -> bool:
    try:
        async with conn.transaction():  # savepoint: a rejected SET must not abort the outer txn
            await conn.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)}")
            await conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")
        return True
    except asyncpg.PostgresError as e:
        log.warning("hnsw settings rejected, searching without them: %r", e)
        return False


async def vector_search(
    kb_dims: dict[str, int],
    query_vec: list[float],
    top_k: int = 5,
    candidate_pool: int = 100,
    conn: asyncpg.Connection | None = None,
) -> list[Hit]:
    """Search the given KBs (id → embedding dim). All KBs must share the query's dimension."""
    dims = {d for d in kb_dims.values() if d}
    if not dims:
        return []  # nothing indexed yet
    dim = len(query_vec)
    if dims != {dim}:
        raise AppError(
            f"Query embedding has {dim} dimensions but the knowledge base index has {sorted(dims)}.",
            type="embedding.dimension_mismatch",
            status_code=409,
            hint="The embedding model changed since indexing. Switch EMBED__MODEL back or re-index the knowledge base.",
        )
    kb_ids = [uuid.UUID(k) for k, d in kb_dims.items() if d]
    sql = f"""
        SELECT c.id, c.document_id, d.filename, c.chunk_index, c.content, c.start_at, c.end_at,
               1 - (c.embedding::halfvec({dim}) <=> $1::halfvec({dim})) AS score
        FROM (
            SELECT id FROM chunks
            WHERE dim = {dim} AND kb_id = ANY($2::uuid[])
            ORDER BY embedding::halfvec({dim}) <=> $1::halfvec({dim})
            LIMIT $3
        ) nn
        JOIN chunks c ON c.id = nn.id
        JOIN documents d ON d.id = c.document_id
    """
    qv = HalfVector(query_vec)
    limit = max(top_k, 1)

    async def run(c: asyncpg.Connection) -> list[asyncpg.Record]:
        async with c.transaction():
            await _apply_hnsw_settings(c, max(candidate_pool, limit))
            return await c.fetch(sql, qv, kb_ids, limit)

    if conn is not None:
        rows = await run(conn)
    else:
        async with pool().acquire() as c:
            rows = await run(c)
    hits = [
        Hit(
            chunk_id=str(r["id"]), document_id=str(r["document_id"]), filename=r["filename"],
            chunk_index=r["chunk_index"], content=r["content"], start_at=r["start_at"], end_at=r["end_at"],
            score=float(r["score"]),
        )  # fmt: skip
        for r in rows
    ]
    return sort_hits(hits)[:top_k]
