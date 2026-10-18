"""Chat: start a turn, follow its events over SSE (resumable), stop it; sessions and messages."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, Header, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.api.envelope import ok
from app.store import repo
from app.streaming.events import Event

router = APIRouter(tags=["chat"])

SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "X-Accel-Buffering": "no",  # disable proxy buffering (nginx)
    "Connection": "keep-alive",
}
KEEPALIVE_S = 15.0


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None
    web_search: bool = Field(
        False, description="Also search the web (self-hosted SearXNG) and cite web results. Off by default."
    )


def sse(ev: Event) -> str:
    return f"id: {ev.id}\nevent: {ev.type}\ndata: {json.dumps(ev.data, ensure_ascii=False)}\n\n"


@router.post("/kb/{kb_id}/chat", status_code=202)
async def chat(request: Request, kb_id: str, body: ChatRequest) -> dict:
    """Starts answering in the background. Follow `events_url` (SSE) for progress and tokens.

    `web_search=true` needs WEB_SEARCH__BASE_URL; otherwise the request fails with `web_search.disabled`."""
    data = await request.app.state.chat.start_turn(
        request.app.state, kb_id, body.question.strip(), body.session_id, web_search=body.web_search
    )
    return ok(data)


def _replay(msg: dict) -> list[Event]:
    """Events for a message whose live log is gone (finished long ago, or the server restarted)."""
    evs = [
        ("init", {"session_id": msg["session_id"], "message_id": msg["id"], "request_id": msg["request_id"]}),
        ("references", {"references": msg["refs"]}),
    ]
    if msg["content"]:
        evs.append(("answer", {"delta": msg["content"]}))
    if msg["status"] == "failed":
        evs.append(("error", {"type": "chat.failed", "message": msg["error"] or "The answer failed.", "hint": "Ask again.", "retry": True}))
    else:
        evs.append(
            ("complete", {
                "final_content": msg["content"], "status": msg["status"], "cited": msg["cited"], "usage": msg["usage"],
                "truncated": msg["truncated"], "is_fallback": msg["is_fallback"], "replayed": True,
            })
        )  # fmt: skip
    return [Event(id=i, type=t, data=d) for i, (t, d) in enumerate(evs, start=1)]


@router.get("/messages/{message_id}/events")
async def message_events(
    request: Request,
    message_id: str,
    from_: int = Query(0, alias="from", ge=0, description="last event id already received (0 = from the start)"),
    last_event_id: str | None = Header(None, alias="Last-Event-ID"),
) -> StreamingResponse:
    after = from_
    if last_event_id and last_event_id.isdigit():
        after = max(after, int(last_event_id))
    log = request.app.state.hub.get(message_id)

    async def live() -> AsyncIterator[str]:
        yield "retry: 2000\n\n"
        async for ev in log.read(after=after, keepalive_s=KEEPALIVE_S):
            yield ": ping\n\n" if ev is None else sse(ev)

    if log is not None:
        return StreamingResponse(live(), media_type="text/event-stream", headers=SSE_HEADERS)

    msg = await repo.get_message(message_id)  # raises message.not_found
    events = [e for e in _replay(msg) if e.id > after]

    async def replay() -> AsyncIterator[str]:
        for ev in events:
            yield sse(ev)

    return StreamingResponse(replay(), media_type="text/event-stream", headers=SSE_HEADERS)


@router.post("/messages/{message_id}/stop")
async def stop(request: Request, message_id: str) -> dict:
    status = await request.app.state.chat.stop(message_id)
    return ok({"message_id": message_id, "status": status})


@router.get("/messages/{message_id}")
async def get_message(message_id: str) -> dict:
    return ok(await repo.get_message(message_id))


@router.get("/kb/{kb_id}/sessions")
async def list_sessions(kb_id: str) -> dict:
    return ok(await repo.list_sessions(kb_id))


@router.get("/sessions/{session_id}/messages")
async def list_messages(session_id: str) -> dict:
    await repo.get_session(session_id)
    return ok(await repo.list_messages(session_id))
