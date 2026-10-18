from __future__ import annotations

from fastapi import APIRouter, Request

from app.api.envelope import ok
from app.providers.doctor import run_doctor
from app.store import db

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> dict:
    try:
        version = await db.pgvector_version()
        database = {"ok": True, "pgvector": version}
    except Exception as e:  # noqa: BLE001 — health must answer even when the DB is down
        database = {"ok": False, "error": repr(e)[:200], "hint": "Start Postgres with `make db-up`, then `make migrate`."}
    return ok({"status": "ok" if database["ok"] else "degraded", "database": database})


@router.get("/health/providers")
async def health_providers(request: Request) -> dict:
    """Provider doctor: availability, embedding dimension vs. index, and fix-it hints."""
    try:
        dims: list[int] | None = await db.indexed_dimensions()
    except Exception:  # noqa: BLE001
        dims = None
    return ok(await run_doctor(request.app.state.providers, dims))
