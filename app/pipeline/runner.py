"""Chat orchestration: starts one `asyncio.Task` per answer, feeds the message's event log, and
persists the result.

Event order (wire contract): init → status* → references → answer* → complete [→ error].
`complete` is appended only after the message row is updated. A user stop saves the partial text
with status `stopped` and is not an error (never triggers the fallback).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.api.errors import AppError
from app.lang import detect_language, language_name
from app.obs import request_id_var
from app.pipeline.core import Builder, ChatContext, Pipeline
from app.pipeline.stages.generate import Fallback, Generate
from app.pipeline.stages.prompt import BuildPrompt, References
from app.pipeline.stages.rewrite import Rewrite
from app.pipeline.stages.search import VectorSearch
from app.pipeline.stages.web_search import ParallelSearch
from app.store import repo
from app.streaming.events import EventHub, EventLog

log = logging.getLogger(__name__)


def _rewrite_for_kb(c: ChatContext) -> bool:
    return c.settings.rewrite.enabled and c.settings.rewrite.for_kb


def retrieval_pipeline() -> Pipeline:
    """The KB-retrieval part of a KB-only turn (no web, no prompt, no LLM answer): what `make eval` scores."""
    return Builder().add_if(_rewrite_for_kb, Rewrite()).add(VectorSearch()).build()


def default_pipeline() -> Pipeline:
    # KB-only turns (the default) run exactly the Phase 1 chain; `REWRITE__FOR_KB` (off) is the wired
    # switch for rewriting the KB query too. Web turns fan out: KB search ∥ (rewrite → web search).
    return (
        Builder()
        .add_if(lambda c: not c.web_search and _rewrite_for_kb(c), Rewrite())
        .add_if(lambda c: not c.web_search, VectorSearch())
        .add_if(lambda c: c.web_search, ParallelSearch())
        .add(References(), Fallback(), BuildPrompt(), Generate())
        .build()
    )


def web_search_disabled() -> AppError:
    return AppError(
        "Web search was requested but is not configured on this server.",
        type="web_search.disabled",
        hint="Send web_search=false, or enable it: set WEB_SEARCH__BASE_URL=http://localhost:8888 in .env, "
        "run `make searxng-up`, restart the API, then check GET /health/providers.",
    )


def _complete_payload(ctx: ChatContext, status: str) -> dict[str, Any]:
    return {
        "final_content": ctx.answer,
        "status": status,
        "cited": ctx.cited,
        "usage": ctx.usage.as_dict(),
        "truncated": ctx.truncated,
        "is_fallback": ctx.is_fallback,
        "total_ms": ctx.elapsed_ms(),
        "first_token_ms": ctx.first_token_ms,
        "degraded": ctx.degraded,
    }


def _refs_for_storage(refs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**r, "content": r["content"][:2000]} for r in refs]


async def run_turn(ctx: ChatContext, events: EventLog, pipeline: Pipeline) -> None:
    request_id_var.set(ctx.request_id)

    async def emit(type_: str, data: dict[str, Any]) -> None:
        if type_ == "status":
            ctx.timeline.append({**data, "t_ms": ctx.elapsed_ms()})
        await events.append(type_, data)

    try:
        await pipeline.run(ctx, emit)
        await repo.finalize_message(
            ctx.message_id, content=ctx.answer, status="done", is_fallback=ctx.is_fallback,
            truncated=ctx.truncated, refs=_refs_for_storage(ctx.references), cited=ctx.cited,
            usage=ctx.usage.as_dict(), timeline=ctx.timeline,
        )  # fmt: skip
        await events.append("complete", _complete_payload(ctx, "done"))
    except asyncio.CancelledError:
        # User pressed stop (or shutdown). Persist the partial answer; shielded so the write survives.
        ctx.answer = ctx.partial_answer()
        try:
            await asyncio.shield(
                repo.finalize_message(
                    ctx.message_id, content=ctx.answer, status="stopped", truncated=False,
                    refs=_refs_for_storage(ctx.references), cited=ctx.cited, usage=ctx.usage.as_dict(),
                    timeline=ctx.timeline,
                )  # fmt: skip
            )
            await events.append("complete", _complete_payload(ctx, "stopped"))
        except Exception:  # noqa: BLE001
            log.exception("failed to persist stopped message")
        raise
    except Exception as e:  # noqa: BLE001 — surfaced to the client as an `error` event
        if isinstance(e, AppError):
            err = e.to_dict()
        else:
            log.exception("chat turn failed")
            err = {"type": "internal.error", "message": "Unexpected error while answering.", "hint": "Retry; report the request id if it persists.", "retry": True}
        ctx.answer = ctx.partial_answer()
        try:
            await repo.finalize_message(
                ctx.message_id, content=ctx.answer, status="failed", refs=_refs_for_storage(ctx.references),
                timeline=ctx.timeline, error=f"{err['type']}: {err['message']}",
            )  # fmt: skip
        except Exception:  # noqa: BLE001
            log.exception("failed to persist failed message")
        await events.append("error", {**err, "request_id": ctx.request_id})
    finally:
        await events.close()


class ChatService:
    def __init__(self, hub: EventHub, pipeline: Pipeline | None = None):
        self.hub = hub
        self.pipeline = pipeline or default_pipeline()

    async def start_turn(
        self, app_state: Any, kb_id: str, question: str, session_id: str | None, web_search: bool = False
    ) -> dict[str, Any]:
        settings = app_state.settings
        if web_search and getattr(app_state.providers, "web_search", None) is None:
            raise web_search_disabled()  # before anything is persisted
        kb = await repo.get_kb(kb_id)
        if session_id:
            session = await repo.get_session(session_id)
            if session["kb_id"] != kb["id"]:
                raise AppError(
                    "This session belongs to a different knowledge base.",
                    type="session.kb_mismatch",
                    hint="Omit session_id to start a new session in this knowledge base.",
                )
        else:
            session = await repo.create_session(kb["id"])
        rid = request_id_var.get()
        user_msg, asst_msg = await repo.create_turn(session["id"], question, rid)
        history = await repo.history_pairs(session["id"], asst_msg["id"], settings.history_turns)

        code = detect_language(question, default=settings.default_language)
        ctx = ChatContext(
            settings=settings, providers=app_state.providers, kb_id=kb["id"], session_id=session["id"],
            message_id=asst_msg["id"], question=question, request_id=rid, history=history, web_search=web_search,
            language_code=code, language=language_name(code),
        )  # fmt: skip
        events = self.hub.create(asst_msg["id"])
        await events.append(
            "init",
            {"session_id": session["id"], "message_id": asst_msg["id"], "user_message_id": user_msg["id"], "request_id": rid},
        )
        task = asyncio.create_task(run_turn(ctx, events, self.pipeline), name=f"chat:{asst_msg['id']}")
        self.hub.attach_task(asst_msg["id"], task)
        return {
            "session_id": session["id"],
            "message_id": asst_msg["id"],
            "user_message_id": user_msg["id"],
            "events_url": f"/messages/{asst_msg['id']}/events",
        }

    async def stop(self, message_id: str) -> str:
        task = self.hub.task(message_id)
        if task is None or task.done():
            msg = await repo.get_message(message_id)
            return msg["status"]
        task.cancel()
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=5)
        except (asyncio.CancelledError, TimeoutError):
            pass
        return "stopped"
