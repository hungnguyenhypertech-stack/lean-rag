"""Data access (raw SQL). Every function takes an explicit connection or uses the pool."""

from __future__ import annotations

import json
import uuid
from dataclasses import astuple, dataclass
from typing import Any

import asyncpg

from app.api.errors import AppError, NotFound
from app.store.db import pool

Conn = asyncpg.Connection | asyncpg.Pool


def _row(r: asyncpg.Record | None) -> dict[str, Any] | None:
    if r is None:
        return None
    out = dict(r)
    for k, v in out.items():
        if isinstance(v, uuid.UUID):
            out[k] = str(v)
        elif hasattr(v, "isoformat"):
            out[k] = v.isoformat()
    return out


def _rows(rs: list[asyncpg.Record]) -> list[dict[str, Any]]:
    return [_row(r) for r in rs]  # type: ignore[misc]


def parse_uuid(value: str, what: str) -> uuid.UUID:
    try:
        return uuid.UUID(str(value))
    except ValueError:
        raise AppError(
            f"'{value}' is not a valid {what} id.", type=f"{what}.invalid_id", hint=f"Use the UUID returned when the {what} was created."
        ) from None


# ---------------------------------------------------------------- knowledge bases

KB_COLS = "id, name, description, embedding_model, embedding_dim, created_at, updated_at"


async def create_kb(name: str, description: str = "") -> dict:
    r = await pool().fetchrow(
        f"INSERT INTO knowledge_bases (name, description) VALUES ($1, $2) RETURNING {KB_COLS}", name, description
    )
    return _row(r)  # type: ignore[return-value]


async def list_kbs() -> list[dict]:
    rs = await pool().fetch(
        f"""SELECT {", ".join("k." + c.strip() for c in KB_COLS.split(","))},
                   (SELECT count(*) FROM documents d WHERE d.kb_id = k.id) AS document_count
            FROM knowledge_bases k ORDER BY k.created_at DESC"""
    )
    return _rows(rs)


async def get_kb(kb_id: str, conn: Conn | None = None) -> dict:
    r = await (conn or pool()).fetchrow(
        f"SELECT {KB_COLS} FROM knowledge_bases WHERE id = $1", parse_uuid(kb_id, "kb")
    )
    if r is None:
        raise NotFound(f"Knowledge base {kb_id} not found.", type="kb.not_found", hint="List knowledge bases with GET /kb.")
    return _row(r)  # type: ignore[return-value]


async def delete_kb(kb_id: str) -> list[str]:
    """Deletes the KB (cascades to documents/chunks/sessions). Returns storage paths to remove."""
    async with pool().acquire() as conn, conn.transaction():
        await get_kb(kb_id, conn)
        paths = [r[0] for r in await conn.fetch("SELECT storage_path FROM documents WHERE kb_id = $1", uuid.UUID(kb_id))]
        await conn.execute("DELETE FROM knowledge_bases WHERE id = $1", uuid.UUID(kb_id))
    return paths


async def bind_kb_embedding(conn: asyncpg.Connection, kb_id: uuid.UUID, model: str, dim: int) -> None:
    """A KB is bound to one embedding model + dim on first indexing (harness rule 4)."""
    r = await conn.fetchrow(
        "SELECT embedding_model, embedding_dim FROM knowledge_bases WHERE id = $1 FOR UPDATE", kb_id
    )
    if r is None:
        raise NotFound(f"Knowledge base {kb_id} not found.", type="kb.not_found")
    if r["embedding_dim"] is None:
        await conn.execute(
            "UPDATE knowledge_bases SET embedding_model = $2, embedding_dim = $3, updated_at = now() WHERE id = $1",
            kb_id, model, dim,
        )  # fmt: skip
    elif r["embedding_dim"] != dim or r["embedding_model"] != model:
        raise AppError(
            f"This knowledge base is indexed with {r['embedding_model']} ({r['embedding_dim']}-d), "
            f"but the configured embedder is {model} ({dim}-d).",
            type="embedding.model_mismatch",
            hint="Switch EMBED__MODEL back, or re-index the knowledge base with the new model.",
            status_code=409,
        )


# ---------------------------------------------------------------- documents

DOC_COLS = (
    "id, kb_id, filename, mime_type, size_bytes, file_hash, status, error_code, error_message, "
    "chunk_count, char_count, created_at, updated_at"
)


async def find_document_by_hash(kb_id: str, file_hash: str) -> dict | None:
    r = await pool().fetchrow(
        f"SELECT {DOC_COLS} FROM documents WHERE kb_id = $1 AND file_hash = $2 AND status <> 'failed' LIMIT 1",
        uuid.UUID(kb_id), file_hash,
    )  # fmt: skip
    return _row(r)


async def create_document_with_job(
    doc_id: uuid.UUID, kb_id: str, filename: str, mime_type: str, size_bytes: int, file_hash: str, storage_path: str
) -> dict:
    async with pool().acquire() as conn, conn.transaction():
        r = await conn.fetchrow(
            f"""INSERT INTO documents (id, kb_id, filename, mime_type, size_bytes, file_hash, storage_path)
                VALUES ($1, $2, $3, $4, $5, $6, $7) RETURNING {DOC_COLS}""",
            doc_id, uuid.UUID(kb_id), filename, mime_type, size_bytes, file_hash, storage_path,
        )  # fmt: skip
        await conn.execute(
            "INSERT INTO jobs (kind, kb_id, document_id) VALUES ('ingest', $1, $2)", uuid.UUID(kb_id), doc_id
        )
        await conn.execute("NOTIFY jobs_new")
    return _row(r)  # type: ignore[return-value]


async def list_documents(kb_id: str) -> list[dict]:
    rs = await pool().fetch(
        f"SELECT {DOC_COLS} FROM documents WHERE kb_id = $1 ORDER BY created_at DESC", parse_uuid(kb_id, "kb")
    )
    return _rows(rs)


async def documents_status(kb_id: str, ids: list[str]) -> list[dict]:
    rs = await pool().fetch(
        "SELECT id, status, error_code, error_message, chunk_count, updated_at FROM documents"
        " WHERE kb_id = $1 AND id = ANY($2::uuid[])",
        parse_uuid(kb_id, "kb"), [parse_uuid(i, "document") for i in ids],
    )  # fmt: skip
    return _rows(rs)


async def get_document(doc_id: uuid.UUID | str, conn: Conn | None = None) -> dict:
    r = await (conn or pool()).fetchrow(
        f"SELECT {DOC_COLS}, storage_path FROM documents WHERE id = $1", parse_uuid(str(doc_id), "document")
    )
    if r is None:
        raise NotFound(f"Document {doc_id} not found.", type="document.not_found", hint="List documents with GET /kb/{kb_id}/documents.")
    return _row(r)  # type: ignore[return-value]


async def delete_document(kb_id: str, doc_id: str) -> str:
    async with pool().acquire() as conn, conn.transaction():
        r = await conn.fetchrow(
            "DELETE FROM documents WHERE id = $1 AND kb_id = $2 RETURNING storage_path",
            parse_uuid(doc_id, "document"), parse_uuid(kb_id, "kb"),
        )  # fmt: skip
    if r is None:
        raise NotFound(f"Document {doc_id} not found in this knowledge base.", type="document.not_found")
    return r[0]


async def set_document_status(
    conn: Conn, doc_id: uuid.UUID, status: str, error_code: str | None = None, error_message: str | None = None
) -> None:
    await conn.execute(
        "UPDATE documents SET status = $2, error_code = $3, error_message = $4, updated_at = now() WHERE id = $1",
        doc_id, status, error_code, error_message,
    )  # fmt: skip


async def document_titles(kb_id: str, limit: int = 50) -> list[str]:
    rs = await pool().fetch(
        "SELECT filename FROM documents WHERE kb_id = $1 AND status = 'ready' ORDER BY created_at DESC LIMIT $2",
        uuid.UUID(kb_id), limit,
    )  # fmt: skip
    return [r[0] for r in rs]


# ---------------------------------------------------------------- chunks


@dataclass(frozen=True)
class ChunkRow:
    """One `chunks` row. Parents (parent-child chunking) have no embedding and a negative chunk_index."""

    id: uuid.UUID
    chunk_index: int
    content: str
    index_text: str
    start_at: int
    end_at: int
    parent_id: uuid.UUID | None = None
    chunk_type: str = "text"
    metadata: str = "{}"  # JSON text
    embedding: Any = None  # HalfVector
    dim: int | None = None
    embedding_model: str | None = None


_CHUNK_COLUMNS = [
    "id", "chunk_index", "content", "index_text", "start_at", "end_at", "parent_id", "chunk_type", "metadata",
    "embedding", "dim", "embedding_model", "kb_id", "document_id",
]  # fmt: skip


async def replace_chunks(conn: asyncpg.Connection, kb_id: uuid.UUID, doc_id: uuid.UUID, rows: list[ChunkRow]) -> None:
    """Atomically (inside the caller's transaction) replace a document's chunks. Parents must come before
    the children that point at them."""
    await conn.execute("DELETE FROM chunks WHERE document_id = $1", doc_id)
    await conn.copy_records_to_table(
        "chunks", records=[(*astuple(r), kb_id, doc_id) for r in rows], columns=_CHUNK_COLUMNS
    )


# ---------------------------------------------------------------- jobs


async def claim_job(conn: Conn) -> dict | None:
    r = await conn.fetchrow(
        """UPDATE jobs SET status = 'running', attempt = attempt + 1, heartbeat_at = now(), updated_at = now(),
                           stage = 'parse', error_code = NULL, error_message = NULL
           WHERE id = (SELECT id FROM jobs WHERE status = 'queued' AND run_after <= now()
                       ORDER BY run_after, id FOR UPDATE SKIP LOCKED LIMIT 1)
           RETURNING id, kind, kb_id, document_id, attempt, max_attempts, payload"""
    )
    return dict(r) if r else None


async def heartbeat(conn: Conn, job_id: int, stage: str | None = None) -> None:
    await conn.execute(
        "UPDATE jobs SET heartbeat_at = now(), stage = COALESCE($2, stage), updated_at = now() WHERE id = $1",
        job_id, stage,
    )  # fmt: skip


async def finish_job(conn: Conn, job_id: int) -> None:
    await conn.execute("UPDATE jobs SET status = 'done', stage = NULL, updated_at = now() WHERE id = $1", job_id)


async def fail_job(conn: Conn, job_id: int, code: str, message: str, retry_in_s: float | None) -> None:
    if retry_in_s is None:
        await conn.execute(
            "UPDATE jobs SET status = 'failed', error_code = $2, error_message = $3, updated_at = now() WHERE id = $1",
            job_id, code, message,
        )  # fmt: skip
    else:
        await conn.execute(
            """UPDATE jobs SET status = 'queued', error_code = $2, error_message = $3, updated_at = now(),
                              run_after = now() + make_interval(secs => $4) WHERE id = $1""",
            job_id, code, message, retry_in_s,
        )  # fmt: skip


# ---------------------------------------------------------------- sessions & messages

MSG_COLS = (
    "id, session_id, role, content, status, is_fallback, truncated, refs, cited, usage, timeline, "
    "request_id, error, created_at, updated_at"
)


def _msg(r: asyncpg.Record | None) -> dict | None:
    out = _row(r)
    if out:
        for k in ("refs", "cited", "usage", "timeline"):
            if isinstance(out.get(k), str):
                out[k] = json.loads(out[k])
    return out


async def create_session(kb_id: str, title: str | None = None) -> dict:
    r = await pool().fetchrow(
        "INSERT INTO sessions (kb_id, title) VALUES ($1, $2) RETURNING id, kb_id, title, created_at, updated_at",
        uuid.UUID(kb_id), title,
    )  # fmt: skip
    return _row(r)  # type: ignore[return-value]


async def get_session(session_id: str) -> dict:
    r = await pool().fetchrow(
        "SELECT id, kb_id, title, created_at, updated_at FROM sessions WHERE id = $1", parse_uuid(session_id, "session")
    )
    if r is None:
        raise NotFound(f"Session {session_id} not found.", type="session.not_found", hint="Omit session_id to start a new session.")
    return _row(r)  # type: ignore[return-value]


async def list_sessions(kb_id: str, limit: int = 50) -> list[dict]:
    """Newest first. `preview` is the first question (sessions have no title until one is generated)."""
    rs = await pool().fetch(
        """SELECT s.id, s.kb_id, s.title, s.created_at, s.updated_at,
                  (SELECT left(m.content, 200) FROM messages m WHERE m.session_id = s.id AND m.role = 'user'
                   ORDER BY m.created_at, m.id LIMIT 1) AS preview,
                  (SELECT count(*) FROM messages m WHERE m.session_id = s.id AND m.role = 'user') AS turn_count
           FROM sessions s WHERE s.kb_id = $1 ORDER BY s.updated_at DESC, s.id LIMIT $2""",
        parse_uuid(kb_id, "kb"), limit,
    )  # fmt: skip
    return _rows(rs)


async def create_turn(session_id: str, question: str, request_id: str | None) -> tuple[dict, dict]:
    """Insert the user message and an empty `streaming` assistant message in one transaction."""
    sid = uuid.UUID(session_id)
    async with pool().acquire() as conn, conn.transaction():
        user = await conn.fetchrow(
            f"INSERT INTO messages (session_id, role, content, request_id) VALUES ($1, 'user', $2, $3) RETURNING {MSG_COLS}",
            sid, question, request_id,
        )  # fmt: skip
        # created_at + 1µs keeps the pair ordered even within one transaction (now() is constant).
        asst = await conn.fetchrow(
            f"""INSERT INTO messages (session_id, role, status, request_id, created_at)
                VALUES ($1, 'assistant', 'streaming', $2, now() + interval '1 microsecond') RETURNING {MSG_COLS}""",
            sid, request_id,
        )  # fmt: skip
        await conn.execute("UPDATE sessions SET updated_at = now() WHERE id = $1", sid)
    return _msg(user), _msg(asst)  # type: ignore[return-value]


async def get_message(message_id: str) -> dict:
    r = await pool().fetchrow(f"SELECT {MSG_COLS} FROM messages WHERE id = $1", parse_uuid(message_id, "message"))
    if r is None:
        raise NotFound(f"Message {message_id} not found.", type="message.not_found")
    return _msg(r)  # type: ignore[return-value]


async def list_messages(session_id: str) -> list[dict]:
    rs = await pool().fetch(
        f"SELECT {MSG_COLS} FROM messages WHERE session_id = $1 ORDER BY created_at, id", parse_uuid(session_id, "session")
    )
    return [_msg(r) for r in rs]  # type: ignore[misc]


async def history_pairs(session_id: str, before_message_id: str, max_turns: int) -> list[tuple[str, str]]:
    """Last `max_turns` completed (question, answer) pairs before the given assistant message."""
    rs = await pool().fetch(
        """SELECT role, content, status, is_fallback FROM messages
           WHERE session_id = $1 AND created_at < (SELECT created_at FROM messages WHERE id = $2)
           ORDER BY created_at, id""",
        uuid.UUID(session_id), uuid.UUID(before_message_id),
    )  # fmt: skip
    pairs: list[tuple[str, str]] = []
    pending_q: str | None = None
    for r in rs:
        if r["role"] == "user":
            pending_q = r["content"]
        elif pending_q is not None and r["status"] in ("done", "stopped") and r["content"]:
            pairs.append((pending_q, r["content"]))
            pending_q = None
    return pairs[-max_turns:] if max_turns > 0 else []


async def finalize_message(
    message_id: str,
    *,
    content: str,
    status: str,
    is_fallback: bool = False,
    truncated: bool = False,
    refs: list | None = None,
    cited: list | None = None,
    usage: dict | None = None,
    timeline: list | None = None,
    error: str | None = None,
) -> None:
    await pool().execute(
        """UPDATE messages SET content = $2, status = $3, is_fallback = $4, truncated = $5, refs = $6::jsonb,
                               cited = $7::jsonb, usage = $8::jsonb, timeline = $9::jsonb, error = $10, updated_at = now()
           WHERE id = $1""",
        uuid.UUID(message_id), content, status, is_fallback, truncated,
        json.dumps(refs or [], ensure_ascii=False), json.dumps(cited or []), json.dumps(usage or {}),
        json.dumps(timeline or [], ensure_ascii=False), error,
    )  # fmt: skip


async def fail_orphaned_streaming_messages() -> int:
    """At startup: answers that were streaming when the process died can't resume (the event log
    is in memory). Mark them failed so clients stop waiting."""
    res = await pool().execute(
        "UPDATE messages SET status = 'failed', error = 'interrupted: server restarted', updated_at = now()"
        " WHERE status = 'streaming'"
    )
    return int(res.split()[-1])
