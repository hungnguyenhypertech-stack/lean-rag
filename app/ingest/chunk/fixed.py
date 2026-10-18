"""Fixed-size chunker (Phase 1 baseline): ~800 chars with ~100 overlap, cut at natural boundaries.

Invariant (tested): `text[c.start_at:c.end_at] == c.content` for every chunk, so later phases can
merge neighbours by exact offsets.
"""

from __future__ import annotations

from dataclasses import dataclass

# Preferred cut points, best first. We look back from the hard limit for the best one.
_BREAKS = ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ")


@dataclass(frozen=True)
class Chunk:
    index: int
    content: str
    start_at: int
    end_at: int


def _find_cut(text: str, start: int, hard_end: int, min_len: int) -> int:
    """Best boundary in text[start+min_len : hard_end]; returns the end offset (exclusive)."""
    if hard_end >= len(text):
        return len(text)
    window_start = start + min_len
    for sep in _BREAKS:
        pos = text.rfind(sep, window_start, hard_end)
        if pos != -1:
            return pos + len(sep)
    return hard_end


def _skip_to_word(text: str, pos: int, limit: int) -> int:
    """Move a chunk start forward to the start of a word so overlaps don't begin mid-word."""
    if pos == 0 or text[pos - 1].isspace():
        return pos
    nxt = pos
    while nxt < limit and not text[nxt].isspace():
        nxt += 1
    while nxt < limit and text[nxt].isspace():
        nxt += 1
    return nxt if nxt < limit else pos


def chunk_fixed(text: str, size: int = 800, overlap: int = 100) -> list[Chunk]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    chunks: list[Chunk] = []
    start, n = 0, len(text)
    while start < n:
        end = _find_cut(text, start, start + size, min_len=size // 2)
        # Trim surrounding whitespace but keep offsets exact.
        s, e = start, end
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            chunks.append(Chunk(index=len(chunks), content=text[s:e], start_at=s, end_at=e))
        if end >= n:
            break
        nxt = _skip_to_word(text, max(end - overlap, start + 1), end)
        start = nxt if nxt > start else end  # always make progress
    return chunks
