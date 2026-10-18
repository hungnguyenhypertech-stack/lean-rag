"""Token estimates without a tokenizer dependency (task 3.8).

Chars-per-token depends on the embedder's tokenizer *and* the language. WeKnora uses one ratio per coarse
language and counts only a–z as Latin (`chunker/tokens.go:22-28`), so accented Vietnamese is treated like
English (4.0 chars/token). Calibrated on our local embedder (`make lab3` → `labs/03-chunking.md`), Vietnamese
costs far more tokens per character, so a "384-token" child sized with the English ratio overflows.

The ratios are settings (`CHUNK_CHARS_PER_TOKEN_VI` / `_EN`); re-calibrate when the embedder changes.
"""

from __future__ import annotations

from app.lang import detect_language

DEFAULT_RATIOS = {"vi": 2.4, "en": 4.2}
MIXED_RATIO = 3.0
SAFETY = 0.9  # undershoot the model limit rather than overshoot it


def document_language(text: str) -> str:
    """Language of a document, from a sample (the question-language detector works on any text)."""
    return detect_language(text[:4000], default="en")


def ratio_for(lang: str, ratios: dict[str, float] | None = None) -> float:
    r = {**DEFAULT_RATIOS, **(ratios or {})}
    return r.get(lang, MIXED_RATIO)


def estimate_tokens(text: str, lang: str, ratios: dict[str, float] | None = None) -> int:
    if not text:
        return 0
    return max(1, round(len(text) / ratio_for(lang, ratios)))


def chars_for_tokens(tokens: int, lang: str, ratios: dict[str, float] | None = None) -> int:
    if tokens <= 0:
        return 0
    return int(tokens * ratio_for(lang, ratios) * SAFETY)
