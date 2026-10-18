"""Observability: JSON logs, request ids, and per-stage trace events.

Harness rule 2: every pipeline stage logs `request_id, stage, input_count, output_count,
latency_ms` and at most the top-3 scores.
"""

from __future__ import annotations

import contextlib
import json
import logging
import logging.handlers
import sys
import time
import uuid
from collections import deque
from collections.abc import Iterator
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)

trace_log = logging.getLogger("trace")


def record_to_dict(record: logging.LogRecord, formatter: logging.Formatter | None = None) -> dict[str, Any]:
    """One log record as a flat dict: the shape used on stdout, in the log file and by /debug/logs."""
    out: dict[str, Any] = {
        "ts": round(record.created, 3),
        "level": record.levelname,
        "logger": record.name,
        "msg": record.getMessage(),
    }
    rid = request_id_var.get()
    if rid:
        out["request_id"] = rid
    extra = getattr(record, "fields", None)
    if extra:
        out.update(extra)
    if record.exc_info:
        out["exc"] = (formatter or logging.Formatter()).formatException(record.exc_info)
    return out


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps(record_to_dict(record, self), ensure_ascii=False, default=str)


_LEVELS = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40, "CRITICAL": 50}


class LogBuffer(logging.Handler):
    """Keeps the last `capacity` records in memory for the in-app log viewer (`GET /debug/logs`).
    Each record gets an increasing `seq` so a viewer can ask for "everything after N"."""

    def __init__(self, capacity: int = 2000):
        super().__init__()
        self.records: deque[dict[str, Any]] = deque(maxlen=capacity)
        self.seq = 0

    def emit(self, record: logging.LogRecord) -> None:
        try:
            item = record_to_dict(record)
            # keep only JSON-safe values
            item = json.loads(json.dumps(item, ensure_ascii=False, default=str))
            self.seq += 1
            item["seq"] = self.seq
            self.records.append(item)
        except Exception:  # noqa: BLE001 — logging must never break the app
            self.handleError(record)

    def query(
        self,
        after: int = 0,
        limit: int = 500,
        level: str | None = None,
        request_id: str | None = None,
        logger: str | None = None,
        q: str | None = None,
    ) -> list[dict[str, Any]]:
        min_level = _LEVELS.get((level or "").upper(), 0)
        needle = (q or "").lower()
        out = []
        for r in list(self.records):
            if r["seq"] <= after:
                continue
            if min_level and _LEVELS.get(r["level"], 0) < min_level:
                continue
            if request_id and r.get("request_id") != request_id:
                continue
            if logger and not r["logger"].startswith(logger):
                continue
            if needle and needle not in json.dumps(r, ensure_ascii=False).lower():
                continue
            out.append(r)
        return out[-limit:] if limit else out


LOG_BUFFER = LogBuffer()


def setup_logging(level: str = "INFO", log_file: str = "", buffer_size: int = 2000) -> None:
    """stdout (JSON lines) + in-memory buffer for the app's Logs panel + optional rotating file."""
    fmt = JsonFormatter()
    stdout = logging.StreamHandler(sys.stdout)
    stdout.setFormatter(fmt)
    handlers: list[logging.Handler] = [stdout, LOG_BUFFER]
    if LOG_BUFFER.records.maxlen != buffer_size:
        LOG_BUFFER.records = deque(LOG_BUFFER.records, maxlen=buffer_size)
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(log_file, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8")
        fh.setFormatter(fmt)
        handlers.append(fh)
    root = logging.getLogger()
    for h in root.handlers:
        if isinstance(h, logging.handlers.RotatingFileHandler):
            h.close()
    root.handlers[:] = handlers
    root.setLevel(level)
    for noisy in ("httpx", "httpcore", "httpx2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def new_request_id() -> str:
    return uuid.uuid4().hex[:16]


class RequestIdMiddleware:
    """Pure ASGI (does not buffer streaming responses). Honours an incoming `X-Request-ID`."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        incoming = dict(scope.get("headers") or []).get(b"x-request-id", b"").decode()[:64]
        rid = incoming or new_request_id()
        token = request_id_var.set(rid)

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                message.setdefault("headers", []).append((b"x-request-id", rid.encode()))
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            request_id_var.reset(token)


@dataclass
class StageTrace:
    stage: str
    input_count: int | None = None
    output_count: int | None = None
    top_scores: list[float] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    degraded: str | None = None  # harness rule 3: record why we degraded

    def set_scores(self, scores: list[float]) -> None:
        self.top_scores = [round(s, 4) for s in sorted(scores, reverse=True)[:3]]


@contextlib.contextmanager
def trace_stage(stage: str, input_count: int | None = None) -> Iterator[StageTrace]:
    """Time a stage and emit one structured `trace` log line when it ends (even on error)."""
    t = StageTrace(stage=stage, input_count=input_count)
    start = time.perf_counter()
    error: str | None = None
    try:
        yield t
    except BaseException as e:
        error = type(e).__name__
        raise
    finally:
        t.latency_ms = round((time.perf_counter() - start) * 1000, 1)
        fields: dict[str, Any] = {
            "stage": t.stage,
            "input_count": t.input_count,
            "output_count": t.output_count,
            "latency_ms": t.latency_ms,
            "top_scores": t.top_scores,
        }
        if t.degraded:
            fields["degraded"] = t.degraded
        if error:
            fields["error"] = error
        fields.update(t.extra)
        trace_log.info("stage", extra={"fields": fields})
