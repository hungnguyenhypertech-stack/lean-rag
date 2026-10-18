"""Ingestion of one document: parse → normalize → chunk → embed → index.

Called by the worker with a job; raises `IngestError` (typed code + hint) on failure.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable

from pgvector import HalfVector

from app.api.errors import AppError
from app.ingest.chunk.fixed import chunk_fixed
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
    chunk_size: int = 800,
    chunk_overlap: int = 100,
    on_stage: OnStage = _noop,
) -> int:
    """Returns the number of chunks indexed."""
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
        chunks = chunk_fixed(text, size=chunk_size, overlap=chunk_overlap)
        t.output_count = len(chunks)
    if not chunks:
        raise IngestError("EMPTY_TEXT", "No text chunks could be produced from the document.")

    await on_stage("embed")
    with trace_stage("ingest.embed", input_count=len(chunks)) as t:
        try:
            vectors = await embedder.embed([c.content for c in chunks], kind="document")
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
                rows = [
                    (c.index, c.content, c.content, c.start_at, c.end_at, HalfVector(v), dim, embedder.model)
                    for c, v in zip(chunks, vectors, strict=True)
                ]
                await repo.replace_chunks(conn, kb_id, doc_id, rows)
                await conn.execute(
                    """UPDATE documents SET status = 'ready', chunk_count = $2, char_count = $3,
                              error_code = NULL, error_message = NULL, updated_at = now() WHERE id = $1""",
                    doc_id, len(chunks), len(text),
                )  # fmt: skip
    return len(chunks)
