"""Ingestion worker: claims jobs with `FOR UPDATE SKIP LOCKED`, heartbeats while working,
retries retryable failures with backoff, and wakes up on `NOTIFY jobs_new` (no busy polling).

Runs standalone (`python -m app.worker`) or inside the API process (`RUN_WORKER_IN_PROCESS=true`).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid

import asyncpg

from app.config import Settings, get_settings
from app.ingest.index import IngestError, ingest_document
from app.obs import new_request_id, request_id_var, setup_logging
from app.providers.base import Embedder
from app.store import db, repo

log = logging.getLogger(__name__)

HEARTBEAT_S = 10.0
IDLE_WAIT_S = 5.0  # fallback wake-up even without a NOTIFY (e.g. delayed retries)


class Worker:
    def __init__(self, settings: Settings, embedder: Embedder, concurrency: int = 2):
        self.settings = settings
        self.embedder = embedder
        self.concurrency = concurrency
        self._wake = asyncio.Event()
        self._stop = asyncio.Event()
        self._listener: asyncpg.Connection | None = None

    async def _listen(self) -> None:
        try:
            self._listener = await asyncpg.connect(self.settings.database_url)
            await self._listener.add_listener("jobs_new", lambda *_: self._wake.set())
        except Exception as e:  # noqa: BLE001 — polling still works
            log.warning("LISTEN jobs_new failed (%r); falling back to polling", e)

    async def run(self) -> None:
        await self._listen()
        slots = asyncio.Semaphore(self.concurrency)
        running: set[asyncio.Task] = set()
        log.info("worker started", extra={"fields": {"concurrency": self.concurrency}})
        try:
            while not self._stop.is_set():
                await slots.acquire()
                job = None
                try:
                    job = await repo.claim_job(db.pool())
                except Exception as e:  # noqa: BLE001 — DB hiccup: back off and retry
                    log.warning("claim_job failed: %r", e)
                if job is None:
                    slots.release()
                    self._wake.clear()
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(self._wake.wait(), IDLE_WAIT_S)
                    continue
                task = asyncio.create_task(self._run_job(job))
                running.add(task)
                task.add_done_callback(lambda t: (running.discard(t), slots.release()))
        finally:
            for t in running:
                t.cancel()
            await asyncio.gather(*running, return_exceptions=True)
            if self._listener is not None:
                await self._listener.close()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    async def _run_job(self, job: dict) -> None:
        request_id_var.set(new_request_id())
        job_id, doc_id = job["id"], job["document_id"]
        log.info("job start", extra={"fields": {"job_id": job_id, "document_id": str(doc_id), "attempt": job["attempt"]}})
        pool = db.pool()
        stage = {"name": "parse"}

        async def beat() -> None:
            while True:
                await asyncio.sleep(HEARTBEAT_S)
                with contextlib.suppress(Exception):
                    await repo.heartbeat(pool, job_id, stage["name"])

        async def on_stage(name: str) -> None:
            stage["name"] = name
            await repo.heartbeat(pool, job_id, name)

        hb = asyncio.create_task(beat())
        try:
            await repo.set_document_status(pool, doc_id, "processing")
            n = await ingest_document(
                uuid.UUID(str(doc_id)),
                self.embedder,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
                on_stage=on_stage,
            )
            await repo.finish_job(pool, job_id)
            log.info("job done", extra={"fields": {"job_id": job_id, "chunks": n}})
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):
                await asyncio.shield(repo.fail_job(pool, job_id, "WORKER_STOPPED", "worker shut down", retry_in_s=1))
                await asyncio.shield(repo.set_document_status(pool, doc_id, "queued"))
            raise
        except Exception as e:  # noqa: BLE001 — every failure is recorded on the job + document
            if isinstance(e, IngestError):
                code, msg, hint, retryable = e.code, e.message, e.hint, e.retryable
            else:
                log.exception("job crashed")
                code, msg, hint, retryable = "INTERNAL", f"Unexpected error: {e!r}"[:500], "Retry the upload; report the request id if it persists.", True
            final = not retryable or job["attempt"] >= job["max_attempts"]
            full_msg = f"{msg} {hint}".strip()
            await repo.fail_job(pool, job_id, code, full_msg, None if final else 5.0 * 2 ** (job["attempt"] - 1))
            await repo.set_document_status(
                pool, doc_id, "failed" if final else "queued", code, full_msg
            )
            log.warning("job failed", extra={"fields": {"job_id": job_id, "error_code": code, "final": final}})
        finally:
            hb.cancel()


async def main() -> None:
    from app.providers.factory import build_embedder
    from app.store.migrate import migrate

    s = get_settings()
    setup_logging(s.log_level, s.log_file.replace('.log', '-worker.log') if s.log_file else '', s.log_buffer_size)
    await migrate(s.database_url)
    await db.connect(s.database_url)
    embedder = build_embedder(s.embed)
    worker = Worker(s, embedder, concurrency=s.worker_concurrency)
    try:
        await worker.run()
    finally:
        await embedder.aclose()
        await db.close()


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(main())
