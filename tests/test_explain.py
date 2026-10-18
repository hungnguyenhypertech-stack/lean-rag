"""Task 2.8 — plan check (skipped when Postgres is down): `EXPLAIN` the exact SQL `vector_search` runs
(`vector_search_sql`), with the `kb_id` filter, the `SET LOCAL` HNSW settings and realistic row counts, and
fail on a sequential scan of `chunks`. Harness rule 8: if someone edits the ORDER BY so it no longer matches
the partial index expression, this test fails."""

from __future__ import annotations

import uuid

import numpy as np
import pytest
from pgvector import HalfVector
from pgvector.asyncpg import register_vector

from app.store.db import ensure_hnsw_index, hnsw_index_name
from app.store.search import _apply_hnsw_settings, vector_search_sql

DIM = 32


async def _seed(pg, rows_per_kb: dict[uuid.UUID, int]) -> None:
    rng = np.random.default_rng(7)
    for kb, n in rows_per_kb.items():
        await pg.execute("INSERT INTO knowledge_bases (id, name, embedding_model, embedding_dim) VALUES ($1, 'k', 'm', $2)", kb, DIM)
        doc = await pg.fetchval(
            "INSERT INTO documents (kb_id, filename, file_hash, storage_path, status) VALUES ($1, 'f', 'h', 'p', 'ready') RETURNING id", kb
        )
        vecs = rng.standard_normal((n, DIM)).astype(np.float32)
        await pg.copy_records_to_table(
            "chunks",
            records=[(uuid.uuid4(), kb, doc, i, "c", "c", 0, 1, HalfVector(v), DIM) for i, v in enumerate(vecs)],
            columns=["id", "kb_id", "document_id", "chunk_index", "content", "index_text", "start_at", "end_at", "embedding", "dim"],
        )


async def _plan(pg, kb_ids: list[uuid.UUID]) -> str:
    q = HalfVector(np.random.default_rng(1).standard_normal(DIM).astype(np.float32))
    async with pg.transaction():
        assert await _apply_hnsw_settings(pg, 100)
        rows = await pg.fetch("EXPLAIN " + vector_search_sql(DIM), q, kb_ids, 5)
    return "\n".join(r[0] for r in rows)


@pytest.mark.db
async def test_vector_query_plan_uses_hnsw_and_never_seq_scans(pg):
    await register_vector(pg)
    big, small = uuid.uuid4(), uuid.uuid4()
    tx = pg.transaction()
    await tx.start()
    try:
        await ensure_hnsw_index(pg, DIM)
        await _seed(pg, {big: 6000, small: 150})
        await pg.execute("ANALYZE chunks")

        plan = await _plan(pg, [big])
        assert hnsw_index_name(DIM) in plan, plan
        assert "Seq Scan on chunks" not in plan, plan

        # A very selective KB may legitimately use the kb_id index + sort instead of HNSW — but never a seq scan.
        plan_small = await _plan(pg, [small])
        assert "Seq Scan on chunks" not in plan_small, plan_small
    finally:
        await tx.rollback()
