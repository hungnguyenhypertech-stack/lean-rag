"""Recursive splitter with exact offsets (task 3.3; WeKnora `splitter.go`, LangChain-style).

Split a range at the coarsest separator that yields pieces ≤ size (paragraph → line → sentence → clause →
word → hard cut), then greedily pack adjacent pieces into chunks ≤ size, repeating trailing pieces up to
`overlap` chars at the start of the next chunk. Separators stay on the left piece, so pieces tile the range
and every chunk is one contiguous slice of the document. Markdown tables have no blank lines, so a table
that fits stays whole and a long one is cut between rows.
"""

from __future__ import annotations

from app.ingest.chunk.types import Span

SEPARATORS = ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ")


def _pieces(text: str, start: int, end: int, size: int, seps: tuple[str, ...]) -> list[tuple[int, int]]:
    if end - start <= size:
        return [(start, end)]
    for i, sep in enumerate(seps):
        bounds, pos = [], start
        while True:
            j = text.find(sep, pos, end)
            if j == -1:
                break
            bounds.append(j + len(sep))
            pos = j + len(sep)
        if not bounds:
            continue
        spans, prev = [], start
        for b in [*bounds, end]:
            if b > prev:
                spans.append((prev, b))
                prev = b
        out: list[tuple[int, int]] = []
        for s, e in spans:
            out.extend([(s, e)] if e - s <= size else _pieces(text, s, e, size, seps[i + 1 :]))
        return out
    return [(p, min(p + size, end)) for p in range(start, end, size)]


def _trim(text: str, s: int, e: int) -> tuple[int, int]:
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e


def split_range(text: str, start: int, end: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Chunk text[start:end]; returns trimmed, non-empty (start, end) spans in order."""
    if size <= 0:
        raise ValueError("size must be > 0")
    overlap = max(0, min(overlap, size // 2))
    pieces = _pieces(text, start, end, size, SEPARATORS)
    spans: list[tuple[int, int]] = []
    cur: list[tuple[int, int]] = []
    for p in pieces:
        if cur and p[1] - cur[0][0] > size:
            spans.append((cur[0][0], cur[-1][1]))
            keep: list[tuple[int, int]] = []
            total = 0
            for q in reversed(cur):
                if total + (q[1] - q[0]) > overlap:
                    break
                keep.insert(0, q)
                total += q[1] - q[0]
            cur = keep
            while cur and p[1] - cur[0][0] > size:
                cur.pop(0)
        cur.append(p)
    if cur:
        spans.append((cur[0][0], cur[-1][1]))
    out = []
    for s, e in spans:
        s, e = _trim(text, s, e)
        if e > s and (not out or (s, e) != out[-1]):
            out.append((s, e))
    return out


def recursive_spans(text: str, size: int, overlap: int) -> list[Span]:
    return [Span(s, e) for s, e in split_range(text, 0, len(text), size, overlap)]
