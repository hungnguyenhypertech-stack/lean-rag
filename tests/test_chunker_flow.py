"""Phase 3 end to end (skipped when Postgres is down): heading + parent-child ingestion through the worker,
`index_text` with the context header, parent rows without embeddings, and search/chat resolving a child
hit to its parent section."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator

import asyncpg
import httpx
import pytest

from app.config import Settings
from app.main import create_app
from app.providers.factory import Providers
from tests.conftest import TEST_DSN, FakeEmbedder, FakeLLM
from tests.test_chunker import POLICY
from tests.test_flow import ask, make_kb, upload, wait_ready


@pytest.fixture
async def pc_client(pg, tmp_path) -> AsyncIterator[httpx.AsyncClient]:
    settings = Settings(
        _env_file=None, log_file="", database_url=TEST_DSN, upload_dir=str(tmp_path / "uploads"), retrieval_top_k=3,
        chunk_strategy="auto", chunk_parent_child=True, chunk_parent_tokens=150, chunk_child_tokens=30,
        chunk_context_header=True,
    )  # fmt: skip
    llm = FakeLLM(text="Own wedding gives 3 days [1].")
    app = create_app(settings, providers=Providers(llm=llm, small_llm=llm, embedder=FakeEmbedder(dim=64), reranker=None), run_worker=True)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t", timeout=20) as c:
            yield c


async def test_parent_child_ingestion_search_and_chat(pc_client):
    c = pc_client
    kb = await make_kb(c, "HR")
    doc = (await upload(c, kb, "leave.md", POLICY))["data"]
    st = await wait_ready(c, kb, doc["id"])
    assert st["status"] == "ready", st

    conn = await asyncpg.connect(TEST_DSN)
    try:
        rows = await conn.fetch(
            "SELECT id, chunk_index, chunk_type, parent_id, dim, content, index_text, start_at, end_at, metadata::text AS meta"
            " FROM chunks WHERE document_id = $1 ORDER BY chunk_index",
            uuid.UUID(doc["id"]),
        )
    finally:
        await conn.close()
    parents = [r for r in rows if r["chunk_type"] == "parent"]
    children = [r for r in rows if r["chunk_type"] == "text"]
    assert parents and children and st["chunk_count"] == len(children)
    assert all(p["dim"] is None and p["chunk_index"] < 0 for p in parents)
    assert all(ch["dim"] == 64 for ch in children)
    parent_ids = {p["id"] for p in parents}
    assert any(ch["parent_id"] in parent_ids for ch in children)
    assert all(ch["index_text"].startswith("Leave policy — HR-1") for ch in children)  # title + header path
    assert all('"tier": "heading"' in ch["meta"] for ch in rows)
    for r in rows:  # offsets reproduce the body (table header prefix aside)
        assert POLICY[r["start_at"] : r["end_at"]] in r["content"]

    r = await c.post(f"/kb/{kb}/search", json={"query": "own wedding marriage certificate days", "top_k": 3})
    hits = r.json()["data"]
    assert hits and len({h["chunk_id"] for h in hits}) == len(hits)  # children of one parent collapse
    top = hits[0]
    assert top["parent_id"] in {str(p) for p in parent_ids} and top["chunk_id"] == top["parent_id"]
    # the parent is the whole "2. Special leave" section (here coalesced with "3." → common breadcrumb)
    assert "## 2. Special leave" in top["content"] and "Own wedding" in top["content"]
    assert top["header_path"].startswith("Leave policy — HR-1")

    _, events = await ask(c, kb, "How many days for my own wedding?")
    refs = next(e["data"]["references"] for e in events if e["type"] == "references")
    assert refs[0]["header_path"].startswith("Leave policy") and "Own wedding" in refs[0]["content"]
    assert events[-1]["type"] == "complete"
