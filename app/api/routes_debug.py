"""Debug endpoints for the in-app Logs panel. Mounted only when `DEBUG_ENDPOINTS=true`.

No auth yet (Phase 7): disable on shared deployments.
"""

from __future__ import annotations

from fastapi import APIRouter, Query, Request

from app.api.envelope import ok
from app.obs import LOG_BUFFER

router = APIRouter(prefix="/debug", tags=["debug"])


@router.get("/logs")
async def logs(
    request: Request,
    after: int = Query(0, ge=0, description="only records with seq > after (for live tailing)"),
    limit: int = Query(500, ge=1, le=2000),
    level: str | None = Query(None, description="minimum level: DEBUG, INFO, WARNING, ERROR"),
    request_id: str | None = Query(None, description="one request / chat answer / ingest job"),
    logger: str | None = Query(None, description="logger name prefix, e.g. trace, app.worker"),
    q: str | None = Query(None, description="case-insensitive text search over the whole record"),
) -> dict:
    """Recent log records from this process (newest last). Stage traces use logger `trace`."""
    records = LOG_BUFFER.query(after=after, limit=limit, level=level, request_id=request_id, logger=logger, q=q)
    return ok(
        records,
        last_seq=LOG_BUFFER.seq,
        buffered=len(LOG_BUFFER.records),
        capacity=LOG_BUFFER.records.maxlen,
        log_file=request.app.state.settings.log_file or None,
    )
