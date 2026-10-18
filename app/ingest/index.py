"""Ingestion of one document: parse → normalize → chunk → embed → index.

Called by the worker with a job; raises `IngestError` (typed code + hint) on failure.
Chunking follows `ChunkConfig` (strategy tiers, parent-child; `app/ingest/chunk/strategy.py`). What gets
embedded is `index_text` (title + header path + content when `chunk_context_header` is on); parents of
parent-child chunking are stored without an embedding (`dim IS NULL`, negative `chunk_index`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import Awaitable, Callable

from pgvector import HalfVector

from app.api.errors import AppError
from app.ingest.chunk.strategy import ChunkConfig, chunk_document
from app.ingest.parse import ParseError, parse_file
from app.obs import trace_stage
from app.providers.base import Embedder, ProviderError
from app.store import db, repo

log = logging.getLogger(__name__)


class IngestError(Exception):
    def __init__(self, code: str, message: str, hint: str = "", retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        self.retryable = retryable


OnStage = Callable[[str], Awaitable[None]]


async def _noop(_: str) -> None:
    return None


async def ingest_document(
    doc_id: uuid.UUID,
    embedder: Embedder,
    config: ChunkConfig | None = None,
    on_stage: OnStage = _noop,
) -> int:
    """Returns the number of (embedded) chunks indexed."""
    cfg = config or ChunkConfig()
    doc = await repo.get_document(doc_id)
    kb_id = uuid.UUID(doc["kb_id"])

    await on_stage("parse")
    with trace_stage("ingest.parse") as t:
        try:
            text = await asyncio.to_thread(parse_file, doc["storage_path"], doc["filename"])
        except ParseError as e:
            raise IngestError(e.code, e.message, e.hint) from e
        except FileNotFoundError as e:
            raise IngestError("FILE_MISSING", "The uploaded file is missing on disk.", "Upload the document again.") from e
        t.output_count = len(text)

    await on_stage("chunk")
    with trace_stage("ingest.chunk", input_count=len(text)) as t:
        try:
            result = await asyncio.to_thread(chunk_document, text, cfg, doc["filename"])
        except ValueError as e:
            raise IngestError("CHUNK_CONFIG", str(e), "Fix CHUNK_STRATEGY / CHUNK_* settings and re-upload.") from e
        chunks = result.chunks
        t.output_count = len(chunks)
        t.extra.update(tier=result.tier, parents=len(result.parents), lang=result.lang, size_chars=result.size_chars,
                       rejected=[f"{a.tier}: {a.reason}" for a in result.attempts if not a.ok])  # fmt: skip
    if not chunks:
        raise IngestError("EMPTY_TEXT", "No text chunks could be produced from the document.")

    await on_stage("embed")
    with trace_stage("ingest.embed", input_count=len(chunks)) as t:
        try:
            vectors = await embedder.embed([result.index_text(c, cfg.context_header) for c in chunks], kind="document")
        except ProviderError as e:
            raise IngestError(
                "EMBED_PROVIDER_DOWN" if e.retryable else "EMBED_FAILED",
                f"Embedding failed: {e.message}"[:500],
                "Check GET /health/providers.",
                retryable=e.retryable,
            ) from e
        dim = len(vectors[0])
        t.output_count = len(vectors)
        t.extra["dim"] = dim
    if any(len(v) != dim for v in vectors):
        raise IngestError("EMBED_FAILED", "The embedder returned vectors of different sizes.")

    await on_stage("index")
    with trace_stage("ingest.index", input_count=len(chunks)):
        async with db.pool().acquire() as conn:
            # Index creation outside the data transaction; the advisory lock avoids two workers racing on it.
            async with conn.transaction():
                await conn.execute("SELECT pg_advisory_xact_lock(727275, $1)", dim)
                await db.ensure_hnsw_index(conn, dim)
            async with conn.transaction():
                try:
                    await repo.bind_kb_embedding(conn, kb_id, embedder.model, dim)
                except AppError as e:
                    raise IngestError("EMBED_MODEL_MISMATCH", e.message, e.hint or "") from e
                parent_ids = [uuid.uuid4() for _ in result.parents]
                parents = [
                    repo.ChunkRow(
                        id=pid, chunk_index=-(p.index + 1), content=p.content, index_text=p.content, start_at=p.start_at,
                        end_at=p.end_at, chunk_type="parent", metadata=_meta(p, result.tier),
                    )  # fmt: skip
                    for pid, p in zip(parent_ids, result.parents, strict=True)
                ]
                children = [
                    repo.ChunkRow(
                        id=uuid.uuid4(), chunk_index=c.index, content=c.content,
                        index_text=result.index_text(c, cfg.context_header), start_at=c.start_at, end_at=c.end_at,
                        parent_id=parent_ids[c.parent_index] if c.parent_index is not None else None,
                        metadata=_meta(c, result.tier), embedding=HalfVector(v), dim=dim, embedding_model=embedder.model,
                    )  # fmt: skip
                    for c, v in zip(chunks, vectors, strict=True)
                ]
                await repo.replace_chunks(conn, kb_id, doc_id, parents + children)
                await conn.execute(
                    """UPDATE documents SET status = 'ready', chunk_count = $2, char_count = $3,
                              error_code = NULL, error_message = NULL, updated_at = now() WHERE id = $1""",
                    doc_id, len(chunks), len(text),
                )  # fmt: skip
    return len(chunks)


def _meta(c, tier: str) -> str:
    meta: dict = {"tier": tier}
    if c.header_path:
        meta["header_path"] = c.path_text
    if c.prefix_len:
        meta["prefix_len"] = c.prefix_len
    return json.dumps(meta, ensure_ascii=False)
