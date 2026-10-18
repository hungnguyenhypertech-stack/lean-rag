"""References + prompt layout (PLAN Phase 1, "prompt layout").

messages = [static system] + trimmed history (raw user questions, answers with <think> stripped)
           + [last user message: sources + date + language + question]

With web search on (`ctx.web_search`) the system prompt is `system_web` (also byte-stable) and web hits
follow the KB sources in their own `<web_sources>` block. One numbering: KB sources 1..k, then web k+1..
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Any

from app import prompts
from app.pipeline.core import ChatContext, Emit
from app.providers.base import ChatMessage, WebHit

_PLACEHOLDER = re.compile(r"\{(\w+)\}")
_THINK = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_BOUNDARY = re.compile(r"</?\s*(?:web_)?sources?\b", re.IGNORECASE)
_CITATION = re.compile(r"\[\d{1,2}\]")


def render(template: str, **values: str) -> str:
    """Single-pass placeholder substitution: inserted values are never re-parsed."""
    return _PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), template)


def escape_source_text(text: str) -> str:
    """Neutralize anything that could close or open a source block (prompt-injection guard)."""
    return _BOUNDARY.sub(lambda m: m.group(0).replace("<", "&lt;"), text)


def escape_attr(text: str) -> str:
    """For attacker-controlled attribute values (web titles/URLs): also keep them inside their quotes."""
    return escape_source_text(text).replace('"', "&quot;")


def system_prompt(web: bool = False) -> str:
    return prompts.load("chat")["system_web" if web else "system"].strip()


def strip_for_history(answer: str, max_chars: int) -> str:
    answer = _THINK.sub("", answer)
    answer = _CITATION.sub("", answer)  # old [n] refer to old sources; keep them out of the new turn
    return answer if len(answer) <= max_chars else answer[:max_chars] + " …"


def build_messages(ctx: ChatContext, today: dt.date | None = None) -> list[ChatMessage]:
    p = prompts.load("chat")
    sources = "\n".join(
        render(p["source"].strip(), n=str(i), title=escape_source_text(h.filename), content=escape_source_text(h.content))
        for i, h in enumerate(ctx.hits, start=1)
    )
    common = {
        "sources": sources,
        "current_date": (today or dt.date.today()).isoformat(),
        "language": ctx.language,
        "question": ctx.question,
    }
    if ctx.web_search:
        first = len(ctx.hits) + 1
        web_sources = "\n".join(
            render(
                p["web_source"].strip(), n=str(i), url=escape_attr(w.url), title=escape_attr(w.title),
                content=escape_source_text(w.content),
            )  # fmt: skip
            for i, w in enumerate(ctx.web_hits, start=first)
        )
        user_turn = render(p["user_turn_web"].strip(), web_sources=web_sources, **common)
    else:
        user_turn = render(p["user_turn"].strip(), **common)
    msgs = [ChatMessage("system", system_prompt(web=ctx.web_search))]
    for q, a in ctx.history[-ctx.settings.history_turns :] if ctx.settings.history_turns else []:
        msgs.append(ChatMessage("user", q))
        msgs.append(ChatMessage("assistant", strip_for_history(a, ctx.settings.history_answer_chars)))
    msgs.append(ChatMessage("user", user_turn))
    return msgs


def web_reference(n: int, w: WebHit) -> dict[str, Any]:
    ref: dict[str, Any] = {
        "n": n,
        "source_type": "web",
        "url": w.url,
        "title": w.title,
        "engine": w.engine,
        "content": w.content,
    }
    if w.score is not None:
        ref["score"] = round(w.score, 4)
    if w.published_at:
        ref["published_at"] = w.published_at
    return ref


class References:
    """Publishes the sources *before* the first answer delta, or switches to the fallback.
    KB hits first, then web hits, one numbering; the fallback only when both are empty."""

    name = "references"

    async def run(self, ctx: ChatContext, emit: Emit) -> None:
        ctx.references = [
            {
                "n": i,
                "source_type": "kb",
                "chunk_id": h.chunk_id,
                "document_id": h.document_id,
                "filename": h.filename,
                "chunk_index": h.chunk_index,
                "score": round(h.score, 4),
                "content": h.content,
                **({"header_path": h.header_path} if h.header_path else {}),
            }
            for i, h in enumerate(ctx.hits, start=1)
        ]
        if ctx.web_search:
            ctx.references += [web_reference(i, w) for i, w in enumerate(ctx.web_hits, start=len(ctx.hits) + 1)]
        await emit("references", {"references": ctx.references})
        if ctx.trace:
            ctx.trace.output_count = len(ctx.references)
            if ctx.web_search:
                ctx.trace.extra.update(kb_count=len(ctx.hits), web_count=len(ctx.web_hits))
        if not ctx.references:
            ctx.is_fallback = True
            if ctx.trace:
                ctx.trace.degraded = "no hits → fallback"


class BuildPrompt:
    name = "prompt"
    skip_on_fallback = True

    async def run(self, ctx: ChatContext, emit: Emit) -> None:
        ctx.messages = build_messages(ctx)
        if ctx.trace:
            ctx.trace.input_count = len(ctx.hits) + (len(ctx.web_hits) if ctx.web_search else 0)
            ctx.trace.output_count = len(ctx.messages)
            ctx.trace.extra["prompt_chars"] = sum(len(m.content) for m in ctx.messages)
