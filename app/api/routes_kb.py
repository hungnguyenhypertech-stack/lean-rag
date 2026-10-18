"""Knowledge bases, documents (upload/status/delete) and raw-chunk search."""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, File, Query, Request, UploadFile
from pydantic import BaseModel, Field

from app.api.envelope import ok
from app.api.errors import AppError, ConfirmationRequired, PayloadTooLarge
from app.ingest.normalize import normalize_query
from app.ingest.parse import SUPPORTED_EXTS
from app.providers.base import ProviderError
from app.store import repo
from app.store.search import vector_search

router = APIRouter(tags=["knowledge bases"])


class KBCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=2000)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=50)


@router.post("/kb", status_code=201)
async def create_kb(body: KBCreate) -> dict:
    return ok(await repo.create_kb(body.name.strip(), body.description))


@router.get("/kb")
async def list_kbs() -> dict:
    return ok(await repo.list_kbs())


@router.get("/kb/{kb_id}")
async def get_kb(kb_id: str) -> dict:
    return ok(await repo.get_kb(kb_id))


def _remove_file(path: str) -> None:
    with contextlib.suppress(OSError):
        os.remove(path)
    with contextlib.suppress(OSError):
        os.rmdir(os.path.dirname(path))


@router.delete("/kb/{kb_id}")
async def delete_kb(kb_id: str, confirm: bool = False) -> dict:
    if not confirm:
        raise ConfirmationRequired("a knowledge base (all its documents, chunks and chat sessions)")
    paths = await repo.delete_kb(kb_id)
    for p in paths:
        _remove_file(p)
    return ok({"deleted": kb_id, "documents_removed": len(paths)})


# ---------------------------------------------------------------- documents

_SAFE_NAME = re.compile(r"[^\w.\- ]+", re.UNICODE)


def safe_filename(name: str) -> str:
    base = os.path.basename(name or "").strip() or "upload"
    base = _SAFE_NAME.sub("_", base)[:180]
    return base.lstrip(".") or "upload"


@router.post("/kb/{kb_id}/documents", status_code=202)
async def upload_document(request: Request, kb_id: str, file: UploadFile = File(...)) -> dict:
    kb = await repo.get_kb(kb_id)
    filename = safe_filename(file.filename or "")
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTS:
        raise AppError(
            f"File type '{ext or '(none)'}' is not supported.",
            type="upload.unsupported_type",
            status_code=415,
            hint=f"Supported types: {', '.join(sorted(SUPPORTED_EXTS))}.",
        )
    settings = request.app.state.settings
    limit = settings.max_upload_mb * 1024 * 1024
    doc_id = uuid.uuid4()
    dest_dir = Path(settings.upload_dir) / kb["id"] / str(doc_id)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / filename
    sha, size = hashlib.sha256(), 0
    try:
        with dest.open("wb") as fh:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    raise PayloadTooLarge(
                        f"File exceeds the {settings.max_upload_mb} MB limit.",
                        hint="Split the document or ask an admin to raise MAX_UPLOAD_MB.",
                        details={"limit_bytes": limit},
                    )
                sha.update(chunk)
                fh.write(chunk)
    except BaseException:
        _remove_file(str(dest))
        raise
    if size == 0:
        _remove_file(str(dest))
        raise AppError("The uploaded file is empty.", type="upload.empty", hint="Choose a non-empty file.")

    digest = sha.hexdigest()
    existing = await repo.find_document_by_hash(kb["id"], digest)
    if existing:
        _remove_file(str(dest))
        return ok(existing, duplicate=True)
    doc = await repo.create_document_with_job(
        doc_id, kb["id"], filename, file.content_type or "application/octet-stream", size, digest, str(dest)
    )
    return ok(doc, duplicate=False)


@router.get("/kb/{kb_id}/documents")
async def list_documents(kb_id: str) -> dict:
    await repo.get_kb(kb_id)
    return ok(await repo.list_documents(kb_id))


@router.get("/kb/{kb_id}/documents/status")
async def documents_status(kb_id: str, ids: str = Query(..., description="comma-separated document ids")) -> dict:
    id_list = [i for i in (s.strip() for s in ids.split(",")) if i][:200]
    return ok(await repo.documents_status(kb_id, id_list))


@router.delete("/kb/{kb_id}/documents/{doc_id}")
async def delete_document(kb_id: str, doc_id: str, confirm: bool = False) -> dict:
    if not confirm:
        raise ConfirmationRequired("a document (and all its chunks)")
    path = await repo.delete_document(kb_id, doc_id)
    _remove_file(path)
    return ok({"deleted": doc_id})


# ---------------------------------------------------------------- search


@router.post("/kb/{kb_id}/search")
async def search(request: Request, kb_id: str, body: SearchRequest) -> dict:
    """Raw chunks for a query (no LLM). Use /chat for an answer."""
    kb = await repo.get_kb(kb_id)
    t0 = time.perf_counter()
    if not kb["embedding_dim"]:
        return ok([], total_ms=0, note="knowledge base has no indexed documents yet")
    q = normalize_query(body.query)
    try:
        qvec = (await request.app.state.providers.embedder.embed([q], kind="query"))[0]
    except ProviderError as e:
        raise AppError(
            f"Embedding provider unavailable: {e.message}"[:300], type="provider.embedding_unavailable",
            status_code=503, retry=True, hint="Check GET /health/providers.",
        ) from e  # fmt: skip
    hits = await vector_search(
        {kb["id"]: kb["embedding_dim"]}, qvec, top_k=body.top_k, candidate_pool=request.app.state.settings.candidate_pool
    )
    return ok([h.as_dict() for h in hits], total_ms=round((time.perf_counter() - t0) * 1000))
