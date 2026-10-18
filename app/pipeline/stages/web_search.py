"""Web search (W.7) and the KB ∥ web fan-out (W.8), modelled on WeKnora `chat_pipeline/search.go`:
KB search on the original question runs concurrently with rewrite → web search; a web failure only
degrades the turn to KB-only, a KB failure still fails it.
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
import unicodedata

from app.ingest.normalize import normalize_query
from app.pipeline.core import ChatContext, Emit, Stage, run_substage
from app.pipeline.stages.rewrite import Rewrite, scrub_pii
from app.pipeline.stages.search import VectorSearch
from app.providers.base import ProviderError, WebHit


def _nfc(hit: WebHit) -> WebHit:
    return dataclasses.replace(
        hit,
        title=normalize_query(hit.title),
        content=normalize_query(hit.content),
        url=unicodedata.normalize("NFC", hit.url),
    )


class WebSearchStage:
    name = "web_search"

    async def run(self, ctx: ChatContext, emit: Emit) -> None:
        t0 = time.perf_counter()
        await emit("status", {"stage": "web_searching", "state": "running"})
        cfg = ctx.settings.web_search
        web = ctx.providers.web_search
        query = ctx.web_query or scrub_pii(normalize_query(ctx.question))[0]
        hits: list[WebHit] = []
        why: str | None = None
        if web is None:
            why = "not configured"
        elif not query:
            why = "empty query"
        else:
            try:
                hits = await asyncio.wait_for(web.search(query, cfg.max_results), timeout=cfg.timeout_s)
                hits = [_nfc(h) for h in hits[: cfg.max_results]]
            except TimeoutError:
                why = "timeout"
            except ProviderError as e:
                why = e.kind
            except Exception as e:  # noqa: BLE001 — harness rule 3: web search never fails the turn
                why = f"error ({type(e).__name__})"
        ctx.web_hits = hits
        done: dict = {"stage": "web_searching", "state": "done", "count": len(hits), "ms": round((time.perf_counter() - t0) * 1000)}
        if why:
            ctx.degraded.append(f"web search: {why}")
            done["degraded"] = f"web search: {why}"
        if ctx.trace:
            ctx.trace.input_count = 1 if query else 0
            ctx.trace.output_count = len(hits)
            ctx.trace.set_scores([h.score for h in hits if h.score is not None])
            ctx.trace.extra["engines"] = sorted({h.engine for h in hits if h.engine})
            if why:
                ctx.trace.degraded = f"web search: {why} → KB only"
        await emit("status", done)


class ParallelSearch:
    """KB search (original question) ∥ (rewrite → web search). Used only when `ctx.web_search`.

    Each sub-stage gets its own `trace_stage` record. With `REWRITE__FOR_KB=true` the rewrite has to
    finish first (KB search needs its output), so it runs before the fan-out.
    """

    name = "parallel_search"

    def __init__(self, kb: Stage | None = None, rewrite: Stage | None = None, web: Stage | None = None):
        self.kb = kb or VectorSearch()
        self.rewrite = rewrite or Rewrite()
        self.web = web or WebSearchStage()

    async def _web_branch(self, ctx: ChatContext, emit: Emit, with_rewrite: bool) -> None:
        try:
            if with_rewrite:
                await run_substage(self.rewrite, ctx, emit)
            await run_substage(self.web, ctx, emit)
        except Exception as e:  # noqa: BLE001 — a bug on the web side must not fail the turn
            ctx.web_hits = []
            ctx.degraded.append(f"web search: error ({type(e).__name__})")

    async def run(self, ctx: ChatContext, emit: Emit) -> None:
        rewrite_first = ctx.settings.rewrite.for_kb
        if rewrite_first:
            try:
                await run_substage(self.rewrite, ctx, emit)
            except Exception as e:  # noqa: BLE001 — Rewrite is fail-soft already; belt and braces
                ctx.degraded.append(f"rewrite: error ({type(e).__name__}) → original question")
        kb_task = asyncio.ensure_future(run_substage(self.kb, ctx, emit))
        web_task = asyncio.ensure_future(self._web_branch(ctx, emit, with_rewrite=not rewrite_first))
        try:
            await asyncio.gather(kb_task, web_task)
        except BaseException:
            # KB search failed (or we were cancelled): don't leave the web branch running.
            web_task.cancel()
            await asyncio.gather(kb_task, web_task, return_exceptions=True)
            raise
        if ctx.trace:
            ctx.trace.input_count = 1
            ctx.trace.output_count = len(ctx.hits) + len(ctx.web_hits)
            ctx.trace.extra.update(kb_count=len(ctx.hits), web_count=len(ctx.web_hits))
            web_degraded = [d for d in ctx.degraded if d.startswith(("web search:", "rewrite:"))]
            if web_degraded:
                ctx.trace.degraded = "; ".join(web_degraded)
