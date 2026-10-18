"""Phase 1 retrieval: embed the query once, vector search within the KB."""

from __future__ import annotations

import time

from app.api.errors import ProviderUnavailable
from app.ingest.normalize import normalize_query
from app.pipeline.core import ChatContext, Emit
from app.providers.base import ProviderError
from app.store import repo
from app.store.search import vector_search


class VectorSearch:
    name = "search"

    async def run(self, ctx: ChatContext, emit: Emit) -> None:
        t0 = time.perf_counter()
        await emit("status", {"stage": "searching", "state": "running"})
        ctx.search_query = normalize_query(ctx.search_query or ctx.question)
        kb = await repo.get_kb(ctx.kb_id)
        hits = []
        candidate_count = 0
        if kb["embedding_dim"]:
            try:
                qvec = (await ctx.providers.embedder.embed([ctx.search_query], kind="query"))[0]
            except ProviderError as e:
                raise ProviderUnavailable(
                    f"The embedding provider is unavailable: {e.message}"[:300],
                    type="provider.embedding_unavailable",
                    hint="Check GET /health/providers, then retry the question.",
                ) from e
            hits = await vector_search(
                {ctx.kb_id: kb["embedding_dim"]},
                qvec,
                top_k=ctx.settings.retrieval_top_k,
                candidate_pool=ctx.settings.candidate_pool,
            )
            candidate_count = len(hits)
            hits = [h for h in hits if h.score >= ctx.settings.min_score]
        ctx.hits = hits
        if ctx.trace:
            ctx.trace.input_count = 1
            ctx.trace.output_count = len(hits)
            ctx.trace.set_scores([h.score for h in hits])
            ctx.trace.extra["candidate_count"] = candidate_count
        await emit(
            "status",
            {
                "stage": "searching",
                "state": "done",
                "count": len(hits),
                "candidate_count": candidate_count,
                "ms": round((time.perf_counter() - t0) * 1000),
            },
        )
