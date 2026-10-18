"""LLM-as-judge: answer correctness (vs. the reference answer) and faithfulness (claims supported by the
sources the model was given). Fail-soft: a judge error or unparsable reply (after one retry) yields
`score=None` with the reason, and the item is left out of that metric's mean (the report counts them).

Faithfulness is *verified*: the judge must quote the supporting source words for each claim, and a claim
only counts as supported when that quote is really in the sources (`quote_in_sources`). A small local judge
otherwise marks almost anything "supported" — with placeholder sources, gemma4:e4b approved every claim.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from app.pipeline.stages.prompt import escape_source_text, render
from app.providers.base import LLM, ChatMessage, GenOptions, ProviderError

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
VERDICT_SCORES = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}
OPTS = GenOptions(temperature=0.0, max_tokens=800, thinking=False)


@lru_cache
def _prompts() -> dict[str, str]:
    return yaml.safe_load((Path(__file__).parent / "prompts" / "judge.yaml").read_text(encoding="utf-8"))


@dataclass
class Judgement:
    score: float | None
    detail: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


def parse_json_object(text: str) -> dict[str, Any]:
    body = _THINK.sub("", text or "").strip()
    fenced = _FENCE.search(body)
    if fenced:
        body = fenced.group(1).strip()
    start = body.find("{")
    if start == -1:
        raise ValueError("no JSON object")
    body = body[start:].rstrip()
    # Small models often stop right before the last closer(s): `{"claims": [...]` → try closing it.
    for suffix in ("", "}", "]}", "}]}", '"}]}'):
        try:
            obj, _ = json.JSONDecoder().raw_decode(body + suffix)
            break
        except json.JSONDecodeError:
            continue
    else:
        raise ValueError("bad JSON")
    if not isinstance(obj, dict):
        raise ValueError("not an object")
    return obj


_NOISE = re.compile(r"[*_`#>|]+")
_TOKEN = re.compile(r"\w+", re.UNICODE)
QUOTE_MIN_OVERLAP = 0.8  # share of the quote's words that must appear, in order-insensitive form, in one source


def _norm(text: str) -> str:
    return " ".join(_NOISE.sub(" ", unicodedata.normalize("NFC", text or "")).lower().split())


def quote_in_sources(quote: str, sources: list[str]) -> bool:
    """Exact (whitespace/markdown/case-insensitive) substring, or ≥ 80% of the quote's words in one source."""
    q = _norm(quote)
    words = _TOKEN.findall(q)
    if len(words) < 2:
        return False
    for src in sources:
        s = _norm(src)
        if q in s:
            return True
        vocab = set(_TOKEN.findall(s))
        if sum(1 for w in words if w in vocab) >= QUOTE_MIN_OVERLAP * len(words):
            return True
    return False


class Judge:
    def __init__(self, llm: LLM, retries: int = 1):
        self.llm = llm
        self.retries = retries

    async def _ask(self, system: str, user: str) -> dict[str, Any]:
        msgs = [ChatMessage("system", system.strip()), ChatMessage("user", user.strip())]
        for attempt in range(self.retries + 1):
            out = await self.llm.complete(msgs, OPTS)
            try:
                return parse_json_object(out.text)
            except ValueError:
                if attempt == self.retries:
                    raise
        raise AssertionError("unreachable")

    async def correctness(self, question: str, expected: str, answer: str) -> Judgement:
        p = _prompts()
        try:
            obj = await self._ask(
                p["correctness_system"], render(p["correctness_user"], question=question, expected=expected, answer=answer)
            )
        except (ProviderError, ValueError) as e:
            return Judgement(None, error=f"judge: {e}"[:200])
        verdict = str(obj.get("verdict", "")).strip().lower()
        if verdict not in VERDICT_SCORES:
            return Judgement(None, {"raw": obj}, error=f"judge: unknown verdict {verdict!r}")
        return Judgement(VERDICT_SCORES[verdict], {"verdict": verdict, "reason": str(obj.get("reason", ""))[:300]})

    async def faithfulness(self, question: str, sources: list[dict[str, Any]], answer: str) -> Judgement:
        p = _prompts()
        rendered = "\n".join(
            f'<source id="{s["n"]}">\n{escape_source_text(s.get("content", ""))}\n</source>' for s in sources
        )
        try:
            obj = await self._ask(
                p["faithfulness_system"], render(p["faithfulness_user"], sources=rendered, question=question, answer=answer)
            )
        except (ProviderError, ValueError) as e:
            return Judgement(None, error=f"judge: {e}"[:200])
        claims = obj.get("claims")
        if not isinstance(claims, list):
            return Judgement(None, {"raw": obj}, error="judge: no claims list")
        claims = [c for c in claims if isinstance(c, dict) and "supported" in c][:10]
        if not claims:
            return Judgement(1.0, {"claims": 0, "unsupported": []})  # nothing asserted → nothing unfaithful
        texts = [s.get("content", "") for s in sources]
        unsupported, unverified = [], 0
        for c in claims:
            if c.get("supported") is not True:
                unsupported.append(str(c.get("claim", ""))[:200])
            elif not quote_in_sources(str(c.get("quote") or ""), texts):
                unverified += 1  # the judge said "supported" but could not point at the words
                unsupported.append("(no matching quote) " + str(c.get("claim", ""))[:180])
        score = (len(claims) - len(unsupported)) / len(claims)
        return Judgement(score, {"claims": len(claims), "unsupported": unsupported, "unverified": unverified})
