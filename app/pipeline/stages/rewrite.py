"""Query rewriter (W.6; a narrow, early form of Phase 6.1).

history + latest question → small LLM → `{"query": "..."}`: a short, self-contained keyword query in
the question's language. Fail-soft (harness rule 3): timeout, provider error, bad JSON, an empty or
overlong query → the original question, recorded in `ctx.degraded` and the trace.

The result is PII-scrubbed (e-mails, phone numbers, runs of ≥ 9 digits) before it may leave the
process: `ctx.web_query`. The unscrubbed rewrite stays in `ctx.rewritten_query` and replaces the KB
search query only when `REWRITE__FOR_KB=true` (off until Phase 2 can measure it).
"""

from __future__ import annotations

import asyncio
import json
import re

from app import prompts
from app.ingest.normalize import normalize_query
from app.pipeline.core import ChatContext, Emit
from app.pipeline.stages.prompt import render, strip_for_history
from app.providers.base import ChatMessage, GenOptions, ProviderError

MAX_QUERY_CHARS = 300
HISTORY_ANSWER_CHARS = 300  # enough to resolve "it"; long answers carry KB text we don't want to echo

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_CONV_TAG = re.compile(r"</?\s*conversation\b", re.IGNORECASE)

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# ≥ 9 digits, optionally grouped by short separators: "0912 345 678", "+84 (28) 3822-1234".
_PHONE = re.compile(r"(?<!\w)\+?\(?\d(?:[\s().-]{0,2}\d){8,}(?!\w)")
_DIGIT_RUN = re.compile(r"\d{9,}")


def scrub_pii(text: str) -> tuple[str, int]:
    """Remove e-mail addresses, phone numbers and long digit runs. Returns (text, number removed)."""
    n = 0
    for pattern in (_EMAIL, _PHONE, _DIGIT_RUN):
        text, k = pattern.subn(" ", text)
        n += k
    return " ".join(text.split()), n


def _conv_safe(text: str) -> str:
    return _CONV_TAG.sub(lambda m: m.group(0).replace("<", "&lt;"), text)


def build_rewrite_messages(ctx: ChatContext) -> list[ChatMessage]:
    p = prompts.load("rewrite")
    turns = ctx.history[-ctx.settings.history_turns :] if ctx.settings.history_turns else []
    lines = []
    for q, a in turns:
        lines.append(render(p["history_user"], text=_conv_safe(" ".join(q.split()))))
        answer = " ".join(strip_for_history(a, HISTORY_ANSWER_CHARS).split())
        lines.append(render(p["history_assistant"], text=_conv_safe(answer)))
    history = "\n".join(lines) if lines else p["no_history"]
    user = render(p["user"].strip(), history=history, question=_conv_safe(ctx.question))
    return [ChatMessage("system", p["system"].strip()), ChatMessage("user", user)]


def parse_rewrite(text: str) -> str:
    """Extract `query` from the model's reply; tolerates ```json fences and surrounding prose.
    Raises ValueError("<why>") when there is no usable query."""
    body = _THINK.sub("", text or "").strip()
    fenced = _FENCE.search(body)
    if fenced:
        body = fenced.group(1).strip()
    start = body.find("{")
    if start == -1:
        raise ValueError("no JSON object")
    try:
        obj, _ = json.JSONDecoder().raw_decode(body[start:])
    except json.JSONDecodeError:
        raise ValueError("bad JSON") from None
    query = obj.get("query") if isinstance(obj, dict) else None
    if not isinstance(query, str):
        raise ValueError("no query field")
    query = normalize_query(query)
    if not query:
        raise ValueError("empty query")
    if len(query) > MAX_QUERY_CHARS:
        raise ValueError("query too long")
    return query


class Rewrite:
    name = "rewrite"

    async def run(self, ctx: ChatContext, emit: Emit) -> None:
        cfg = ctx.settings.rewrite
        original = normalize_query(ctx.question)
        query, why = original, None
        if cfg.enabled:
            opts = GenOptions(temperature=cfg.temperature, max_tokens=cfg.max_tokens, thinking=False)
            try:
                out = await asyncio.wait_for(
                    ctx.providers.small_llm.complete(build_rewrite_messages(ctx), opts), timeout=cfg.timeout_s
                )
                query = parse_rewrite(out.text)
            except TimeoutError:
                why = "timeout"
            except ProviderError as e:
                why = e.kind
            except ValueError as e:
                why = str(e)
        ctx.rewritten_query = query
        scrubbed, removed = scrub_pii(query)
        if not scrubbed and query != original:  # the rewrite was all PII: try the question itself
            scrubbed, more = scrub_pii(original)
            removed += more
        ctx.web_query = scrubbed
        if cfg.for_kb:
            ctx.search_query = query
        if why:
            ctx.degraded.append(f"rewrite: {why} → original question")
        if ctx.trace:
            ctx.trace.input_count = len(ctx.history) + 1
            ctx.trace.output_count = 1 if ctx.web_query else 0
            ctx.trace.extra.update(
                enabled=cfg.enabled, rewritten=cfg.enabled and why is None, for_kb=cfg.for_kb,
                query_chars=len(ctx.web_query), pii_removed=removed,
            )  # fmt: skip
            if why:
                ctx.trace.degraded = f"rewrite failed ({why}) → original question"
