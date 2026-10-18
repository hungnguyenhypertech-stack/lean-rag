"""Chunker preview (task 3.9; WeKnora `handler/chunker_debug.go`): see how a document would be chunked —
which tier won and why the others were rejected — without indexing anything.

Limits: 64k chars of input, 500 chunks returned, 5 s of chunking. Defaults come from the server's
`CHUNK_*` settings; every field in the body overrides one of them.
"""

from __future__ import annotations

import asyncio
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, File, Form, Request, UploadFile
from pydantic import BaseModel, Field

from app.api.envelope import ok
from app.api.errors import AppError, PayloadTooLarge
from app.ingest.chunk.strategy import ChunkConfig, ChunkResult, chunk_document
from app.ingest.chunk.tokens import estimate_tokens
from app.ingest.normalize import normalize_text
from app.ingest.parse import SUPPORTED_EXTS, ParseError, parse_file

router = APIRouter(tags=["chunker"])

MAX_CHARS = 64_000
MAX_CHUNKS = 500
TIMEOUT_S = 5.0


class ChunkOptions(BaseModel):
    strategy: Literal["fixed", "recursive", "heading", "auto"] | None = None
    size: int | None = Field(None, ge=50, le=20_000, description="target chunk size in chars")
    overlap: int | None = Field(None, ge=0, le=5_000)
    size_tokens: int | None = Field(None, ge=0, le=8_000, description="> 0: size in tokens instead of chars")
    parent_child: bool | None = None
    child_tokens: int | None = Field(None, ge=16, le=4_000)
    parent_tokens: int | None = Field(None, ge=64, le=16_000)
    table_header: bool | None = None
    context_header: bool | None = None


class PreviewRequest(ChunkOptions):
    text: str = Field(min_length=1, description=f"Markdown or plain text, at most {MAX_CHARS} chars")
    filename: str | None = Field(None, max_length=200, description="used for the document title")


def _config(settings: Any, opts: ChunkOptions) -> ChunkConfig:
    cfg = ChunkConfig.from_settings(settings)
    changes = {k: v for k, v in opts.model_dump(exclude={"text", "filename"}).items() if v is not None}
    return replace(cfg, **changes)


def _chunk_json(r: ChunkResult, c, cfg: ChunkConfig) -> dict[str, Any]:
    out = {
        "index": c.index, "start_at": c.start_at, "end_at": c.end_at, "chars": len(c.content),
        "tokens_est": estimate_tokens(c.content, r.lang, cfg.ratios), "header_path": c.path_text,
        "prefix_len": c.prefix_len, "content": c.content,
    }  # fmt: skip
    if c.parent_index is not None:
        out["parent_index"] = c.parent_index
    return out


async def _preview(request: Request, text: str, filename: str | None, opts: ChunkOptions) -> dict:
    text = normalize_text(text)
    if len(text) > MAX_CHARS:
        raise PayloadTooLarge(
            f"Preview accepts at most {MAX_CHARS} characters; this text has {len(text)}.",
            type="chunker.too_large", hint="Preview a representative excerpt of the document.",
        )  # fmt: skip
    cfg = _config(request.app.state.settings, opts)
    try:
        r = await asyncio.wait_for(asyncio.to_thread(chunk_document, text, cfg, filename), TIMEOUT_S)
    except TimeoutError:
        raise AppError(
            f"Chunking took longer than {TIMEOUT_S:.0f} s.", type="chunker.timeout", status_code=422,
            hint="Preview a shorter excerpt, or use a larger size.",
        ) from None  # fmt: skip
    except ValueError as e:
        raise AppError(str(e), type="chunker.invalid_config", hint="Check the strategy and sizes.") from None
    rejected = [f"{a.tier}: {a.reason}" for a in r.attempts if not a.ok]
    data = {
        "tier": r.tier,
        "why": "earlier tiers were rejected — " + "; ".join(rejected) if rejected else "first tier in the chain",
        "attempts": [{"tier": a.tier, "accepted": a.ok, "reason": a.reason, "chunks": a.chunks} for a in r.attempts],
        "profile": r.profile,
        "language": r.lang,
        "title": r.title,
        "config": {**cfg.as_dict(), "effective_size_chars": r.size_chars, "effective_overlap_chars": r.overlap_chars},
        "chunk_count": len(r.chunks),
        "parent_count": len(r.parents),
        "chunks": [{**_chunk_json(r, c, cfg), "index_text": r.index_text(c, cfg.context_header)} for c in r.chunks[:MAX_CHUNKS]],
        "parents": [_chunk_json(r, p, cfg) for p in r.parents[:MAX_CHUNKS]],
    }  # fmt: skip
    return ok(data, truncated=len(r.chunks) > MAX_CHUNKS, total_chars=len(text))


@router.post("/chunker/preview")
async def preview(request: Request, body: PreviewRequest) -> dict:
    """Chunk the given text with the server's chunking settings (or the overrides in the body)."""
    return await _preview(request, body.text, body.filename, body)


@router.post("/chunker/preview/file")
async def preview_file(
    request: Request,
    file: UploadFile = File(...),
    strategy: Literal["fixed", "recursive", "heading", "auto"] | None = Form(None),
    size: int | None = Form(None),
    size_tokens: int | None = Form(None),
    parent_child: bool | None = Form(None),
) -> dict:
    """Parse an uploaded file exactly like ingestion does (PDF/DOCX/… → Markdown), then preview its chunks."""
    name = Path(file.filename or "upload").name
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED_EXTS:
        raise AppError(
            f"File type '{ext or '(none)'}' is not supported.", type="upload.unsupported_type", status_code=415,
            hint=f"Supported types: {', '.join(sorted(SUPPORTED_EXTS))}.",
        )  # fmt: skip
    data = await file.read(request.app.state.settings.max_upload_mb * 1024 * 1024 + 1)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"preview{ext}"
        await asyncio.to_thread(path.write_bytes, data)
        try:
            text = await asyncio.to_thread(parse_file, path, name)
        except ParseError as e:
            raise AppError(e.message, type=f"parse.{e.code.lower()}", status_code=422, hint=e.hint or None) from None
    opts = ChunkOptions(strategy=strategy, size=size, size_tokens=size_tokens, parent_child=parent_child)
    return await _preview(request, text, name, opts)
