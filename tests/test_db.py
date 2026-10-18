"""DB tests (skipped when Postgres is down): migrations, pgvector version, per-dim HNSW index."""

from __future__ import annotations

from pgvector import HalfVector
from pgvector.asyncpg import register_vector

from app.store.db import ensure_hnsw_index, hnsw_index_name
from app.store.migrate import migrate
from tests.conftest import TEST_DSN


async def test_migrations_are_idempotent(pg):
    assert await migrate(TEST_DSN) == []


async def test_pgvector_supports_iterative_scan(pg):
    version = await pg.fetchval("SELECT extversion FROM pg_extension WHERE extname='vector'")
    major, minor = (int(x) for x in version.split(".")[:2])
    assert (major, minor) >= (0, 8), version


async def test_hnsw_partial_index_is_used_by_matching_expression(pg):
    await register_vector(pg)
    dim = 8
    tx = pg.transaction()
    await tx.start()  # always rolled back: keeps the dev DB clean
    try:
        await ensure_hnsw_index(pg, dim)
        kb = await pg.fetchval("INSERT INTO knowledge_bases (name) VALUES ('t') RETURNING id")
        doc = await pg.fetchval(
            "INSERT INTO documents (kb_id, filename, file_hash, storage_path) VALUES ($1,'f','h','p') RETURNING id", kb
        )
        rows = [(kb, doc, i, f"c{i}", f"c{i}", 0, 1, HalfVector([float(i % 3 == j) for j in range(dim)]), dim) for i in range(50)]
        await pg.executemany(
            "INSERT INTO chunks (kb_id, document_id, chunk_index, content, index_text, start_at, end_at, embedding, dim)"
            " VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)",
            rows,
        )
        await pg.execute("ANALYZE chunks")
        await pg.execute("SET LOCAL enable_seqscan = off")
        q = HalfVector([1.0] + [0.0] * (dim - 1))
        plan = "\n".join(
            r[0]
            for r in await pg.fetch(
                # kb_id filtering + realistic plans are checked by the Phase 2 EXPLAIN test (task 2.8)
                f"EXPLAIN SELECT id FROM chunks WHERE dim = {dim}"
                f" ORDER BY embedding::halfvec({dim}) <=> $1::halfvec({dim}) LIMIT 5",
                q,
            )
        )
        assert hnsw_index_name(dim) in plan, plan
        # Different expression (no cast) → the partial expression index cannot serve the ORDER BY.
        plan2 = "\n".join(
            r[0]
            for r in await pg.fetch(
                f"EXPLAIN SELECT id FROM chunks WHERE dim = {dim} ORDER BY embedding <=> $1 LIMIT 5", q
            )
        )
        assert hnsw_index_name(dim) not in plan2
    finally:
        await tx.rollback()
