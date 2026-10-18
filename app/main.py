"""FastAPI entry point: `uvicorn app.main:app`."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.api import routes_chat, routes_chunker, routes_debug, routes_health, routes_kb
from app.api.envelope import install_error_handlers
from app.api.upload_limit import UploadLimitMiddleware
from app.config import Settings, get_settings
from app.obs import RequestIdMiddleware, setup_logging
from app.pipeline.runner import ChatService
from app.providers.factory import Providers
from app.store import db, repo
from app.streaming.events import EventHub

log = logging.getLogger(__name__)

WEB_DIR = Path(__file__).parent / "web"


def create_app(
    settings: Settings | None = None, providers: Providers | None = None, run_worker: bool | None = None
) -> FastAPI:
    settings = settings or get_settings()
    run_worker = settings.run_worker_in_process if run_worker is None else run_worker

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        setup_logging(settings.log_level, settings.log_file, settings.log_buffer_size)
        db_ok = False
        try:
            await db.connect(settings.database_url)
            n = await repo.fail_orphaned_streaming_messages()
            if n:
                log.warning("marked %d interrupted streaming answers as failed", n)
            db_ok = True
        except Exception as e:  # noqa: BLE001 — start degraded; /health says why
            log.error("database unavailable at startup: %r", e)
        app.state.providers = providers or Providers.from_settings(settings)
        app.state.hub = EventHub(ttl_s=settings.event_log_ttl_s)
        app.state.hub.start()
        app.state.chat = ChatService(app.state.hub)

        worker_task = None
        if run_worker and db_ok:
            from app.worker import Worker

            worker = Worker(settings, app.state.providers.embedder, concurrency=settings.worker_concurrency)
            worker_task = asyncio.create_task(worker.run(), name="ingest-worker")
        try:
            yield
        finally:
            if worker_task:
                worker.stop()
                worker_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await worker_task
            await app.state.hub.shutdown()
            await app.state.providers.aclose()
            await db.close()

    app = FastAPI(title="Lean RAG", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.add_middleware(UploadLimitMiddleware, max_bytes=settings.max_upload_mb * 1024 * 1024)
    app.add_middleware(RequestIdMiddleware)  # added last = outermost, so every response gets an id
    install_error_handlers(app)
    app.include_router(routes_health.router)
    app.include_router(routes_kb.router)
    app.include_router(routes_chat.router)
    app.include_router(routes_chunker.router)
    if settings.debug_endpoints:
        app.include_router(routes_debug.router)

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        # no-cache: the browser revalidates, so UI edits show up on a normal reload
        return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    return app


app = create_app()
