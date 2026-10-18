"""Generation (streamed, citation-filtered) and the fixed fallback."""

from __future__ import annotations

import time

from app import prompts
from app.api.errors import ProviderUnavailable
from app.pipeline.citations import CitationFilter
from app.pipeline.core import ChatContext, Emit
from app.providers.base import GenOptions, ProviderError
from app.store import repo


class Generate:
    name = "generate"
    skip_on_fallback = True

    def __init__(self, temperature: float | None = 0.2):
        self.temperature = temperature

    async def run(self, ctx: ChatContext, emit: Emit) -> None:
        t0 = time.perf_counter()
        await emit("status", {"stage": "generating", "state": "running"})
        cf = CitationFilter(len(ctx.references))
        ctx.cited = cf.cited  # same list: a user stop keeps the citations seen so far
        parts = ctx.answer_parts
        done_seen = False

        async def out(text: str) -> None:
            if text:
                if ctx.first_token_ms is None:
                    ctx.first_token_ms = ctx.elapsed_ms()
                parts.append(text)
                await emit("answer", {"delta": text})

        try:
            async for chunk in ctx.providers.llm.stream(ctx.messages, GenOptions(temperature=self.temperature)):
                if chunk.done:
                    if done_seen:  # guard against providers that signal completion twice
                        continue
                    done_seen = True
                    ctx.finish_reason = chunk.finish_reason
                    if chunk.usage:
                        ctx.usage = chunk.usage
                    continue
                if done_seen:
                    continue
                await out(cf.feed(chunk.delta))
        except ProviderError as e:
            if parts:  # keep what we have; mark it
                ctx.degraded.append(f"generation interrupted: {e.kind}")
                ctx.finish_reason = "error"
            else:
                raise ProviderUnavailable(
                    f"The language model is unavailable: {e.message}"[:300],
                    type="provider.llm_unavailable",
                    hint="Check GET /health/providers, then ask again.",
                ) from e
        await out(cf.flush())
        ctx.answer = "".join(parts).strip()
        ctx.cited = cf.cited
        ctx.truncated = ctx.finish_reason == "length"
        if ctx.trace:
            ctx.trace.input_count = len(ctx.references)
            ctx.trace.output_count = len(ctx.answer)
            ctx.trace.extra.update(
                finish_reason=ctx.finish_reason, first_token_ms=ctx.first_token_ms, cited=ctx.cited,
                **{f"usage_{k}": v for k, v in ctx.usage.as_dict().items()},
            )
            if ctx.degraded:
                ctx.trace.degraded = "; ".join(ctx.degraded)
        await emit(
            "status",
            {"stage": "generating", "state": "done", "ms": round((time.perf_counter() - t0) * 1000)},
        )


class Fallback:
    """Fixed decline + the list of available documents. Never answers from general knowledge (PLAN §6)."""

    name = "fallback"

    async def run(self, ctx: ChatContext, emit: Emit) -> None:
        if not ctx.is_fallback:
            return
        p = prompts.load("chat")
        titles = await repo.document_titles(ctx.kb_id, limit=50)
        if titles:
            text = prompts.localized(p["fallback"], ctx.language_code) + "\n\n" + prompts.localized(
                p["fallback_related"], ctx.language_code
            ).replace("{titles}", ", ".join(titles))
        else:
            text = prompts.localized(p["fallback_empty_kb"], ctx.language_code)
        ctx.answer = text
        await emit("answer", {"delta": text})
