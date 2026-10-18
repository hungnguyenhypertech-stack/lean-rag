"""Pipeline core: a context object mutated by a chain of stages (port of WeKnora's
`chat_pipeline` plugin chain, `types/chat_manage.go`)."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.config import Settings
from app.obs import StageTrace, trace_stage
from app.providers.base import ChatMessage, Usage, WebHit
from app.providers.factory import Providers
from app.store.search import Hit

Emit = Callable[[str, dict[str, Any]], Awaitable[None]]

# The running stage's trace. A ContextVar rather than a plain attribute so that sub-stages run
# concurrently (`ParallelSearch` → `asyncio.gather`, one task each) each see their own trace:
# every task gets a copy of the context, so a set inside one task never leaks into its siblings.
_TRACE: ContextVar[StageTrace | None] = ContextVar("stage_trace", default=None)


@dataclass
class ChatContext:
    settings: Settings
    providers: Providers
    kb_id: str
    session_id: str
    message_id: str
    question: str
    request_id: str | None = None
    history: list[tuple[str, str]] = field(default_factory=list)
    web_search: bool = False  # per request; off by default (KB-only path unchanged)
    language_code: str = "en"
    language: str = "English"
    started: float = field(default_factory=time.perf_counter)
    first_token_ms: float | None = None

    # filled by stages
    search_query: str = ""
    hits: list[Hit] = field(default_factory=list)
    rewritten_query: str = ""  # rewriter output before the PII scrub (stays in-process; KB search if REWRITE__FOR_KB)
    web_query: str = ""  # what is sent to the web search engine (rewritten, PII-scrubbed)
    web_hits: list[WebHit] = field(default_factory=list)
    references: list[dict[str, Any]] = field(default_factory=list)
    messages: list[ChatMessage] = field(default_factory=list)
    answer: str = ""
    answer_parts: list[str] = field(default_factory=list)  # streamed so far (partial text on stop)
    cited: list[int] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    truncated: bool = False
    finish_reason: str | None = None
    is_fallback: bool = False
    timeline: list[dict[str, Any]] = field(default_factory=list)
    degraded: list[str] = field(default_factory=list)

    @property
    def trace(self) -> StageTrace | None:
        """The running stage's trace; stages fill counts/scores (harness rule 2). Task-local, see `_TRACE`."""
        return _TRACE.get()

    @trace.setter
    def trace(self, t: StageTrace | None) -> None:
        _TRACE.set(t)

    @property
    def has_history(self) -> bool:
        return bool(self.history)

    def partial_answer(self) -> str:
        return self.answer or "".join(self.answer_parts).strip()

    def elapsed_ms(self) -> int:
        return round((time.perf_counter() - self.started) * 1000)


class Stage(Protocol):
    name: str

    async def run(self, ctx: ChatContext, emit: Emit) -> None: ...


@dataclass
class _Step:
    stage: Stage
    when: Callable[[ChatContext], bool] | None = None


class Pipeline:
    def __init__(self, steps: list[_Step]):
        self.steps = steps

    @property
    def names(self) -> list[str]:
        return [s.stage.name for s in self.steps]

    async def run(self, ctx: ChatContext, emit: Emit) -> None:
        for step in self.steps:
            if ctx.is_fallback and getattr(step.stage, "skip_on_fallback", False):
                continue
            if step.when is not None and not step.when(ctx):
                continue
            with trace_stage(f"chat.{step.stage.name}") as t:
                t.extra["message_id"] = ctx.message_id
                ctx.trace = t
                try:
                    await step.stage.run(ctx, emit)
                finally:
                    ctx.trace = None


async def run_substage(stage: Stage, ctx: ChatContext, emit: Emit) -> None:
    """Run a stage nested inside another one with its own `trace_stage` record (the Pipeline only
    wraps top-level stages). Restores the parent's trace afterwards."""
    with trace_stage(f"chat.{stage.name}") as t:
        t.extra["message_id"] = ctx.message_id
        token = _TRACE.set(t)
        try:
            await stage.run(ctx, emit)
        finally:
            _TRACE.reset(token)


class Builder:
    def __init__(self) -> None:
        self._steps: list[_Step] = []

    def add(self, *stages: Stage) -> Builder:
        self._steps.extend(_Step(s) for s in stages)
        return self

    def add_if(self, cond: Callable[[ChatContext], bool], *stages: Stage) -> Builder:
        self._steps.extend(_Step(s, cond) for s in stages)
        return self

    def build(self) -> Pipeline:
        return Pipeline(list(self._steps))
