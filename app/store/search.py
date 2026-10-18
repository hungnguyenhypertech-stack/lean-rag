"""Vector search on pgvector, done so the HNSW index is actually used.

- `ORDER BY c.embedding::halfvec(d) <=> $q::halfvec(d)` + `WHERE c.dim = d` — the exact expression of
  the partial index (`ensure_hnsw_index`), otherwise Postgres sequential-scans (WeKnora 000059).
- Per query, inside a transaction: `SET LOCAL hnsw.ef_search = <pool>` and
  `SET LOCAL hnsw.iterative_scan = strict_order`, so a selective `kb_id` filter doesn't starve the
  result (pgvector ≥ 0.8). If the server rejects the settings we carry on without them.
- Parent-child chunking (Phase 3): children are what is embedded; a child hit is replaced by its parent
  section (content + offsets), several children of one parent collapse into one hit with the best score.
  We fetch `PARENT_OVERFETCH × top_k` children so `top_k` distinct parents remain.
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

PARENT_OVERFETCH = 4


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
    header_path: str = ""
    parent_id: str | None = None  # set when this hit was resolved from a child to its parent section

    def as_dict(self) -> dict:
        return asdict(self)


def sort_hits(hits: list[Hit]) -> list[Hit]:
    """Deterministic order (harness rule 7): score desc, then document, chunk index, id."""
    return sorted(hits, key=lambda h: (-round(h.score, 6), h.document_id, h.chunk_index, h.chunk_id))


def vector_search_sql(dim: int) -> str:
    """$1 = query halfvec, $2 = kb ids (uuid[]), $3 = limit. The inner ORDER BY is the exact expression of the
    partial HNSW index; `tests/test_explain.py` EXPLAINs this very string and fails on a sequential scan."""
    dim = int(dim)
    return f"""
        SELECT c.id, c.document_id, d.filename, c.chunk_index, c.content, c.start_at, c.end_at,
               c.parent_id, coalesce(c.metadata->>'header_path', '') AS header_path,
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
    sql = vector_search_sql(dim)
    qv = HalfVector(query_vec)
    limit = max(top_k, 1) * PARENT_OVERFETCH

    async def run(c: asyncpg.Connection) -> tuple[list[asyncpg.Record], dict[uuid.UUID, asyncpg.Record]]:
        async with c.transaction():
            await _apply_hnsw_settings(c, max(candidate_pool, limit))
            rows = await c.fetch(sql, qv, kb_ids, limit)
        parent_ids = list({r["parent_id"] for r in rows if r["parent_id"] is not None})
        parents = {}
        if parent_ids:
            parents = {
                p["id"]: p
                for p in await c.fetch(
                    "SELECT id, content, start_at, end_at, coalesce(metadata->>'header_path', '') AS header_path"
                    " FROM chunks WHERE id = ANY($1::uuid[]) AND kb_id = ANY($2::uuid[])",
                    parent_ids, kb_ids,
                )  # fmt: skip
            }
        return rows, parents

    if conn is not None:
        rows, parents = await run(conn)
    else:
        async with pool().acquire() as c:
            rows, parents = await run(c)
    hits = []
    for r in rows:
        p = parents.get(r["parent_id"]) if r["parent_id"] is not None else None
        src = p or r
        hits.append(
            Hit(
                chunk_id=str(src["id"]), document_id=str(r["document_id"]), filename=r["filename"],
                chunk_index=r["chunk_index"], content=src["content"], start_at=src["start_at"], end_at=src["end_at"],
                score=float(r["score"]), header_path=src["header_path"], parent_id=str(p["id"]) if p else None,
            )  # fmt: skip
        )
    return dedupe(sort_hits(hits))[:top_k]


def dedupe(hits: list[Hit]) -> list[Hit]:
    """Keep the first (best-ranked) hit per chunk id — several children resolve to the same parent."""
    seen: set[str] = set()
    out = []
    for h in hits:
        if h.chunk_id not in seen:
            seen.add(h.chunk_id)
            out.append(h)
    return out
