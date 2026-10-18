"""Heading-aware splitter (task 3.2; WeKnora `heading_splitter.go`).

1. Cut the document at every heading into sections; each carries its breadcrumb
   (`("Leave policy", "1. Annual leave", "1.2 Carry-over")`). A heading with no text of its own (directly
   followed by a sub-heading) is attached to the section after it, so no chunk ends with a dangling heading.
2. Coalesce small neighbours that share an ancestor (current < max(size/2, 200) chars and the merged size
   ≤ size); the merged breadcrumb is their common prefix (WeKnora `coalesceTinyChunks`).
3. Sections longer than `size` are split recursively inside the section and keep its breadcrumb.
"""

from __future__ import annotations

import re

from app.ingest.chunk.recursive import split_range
from app.ingest.chunk.structure import Structure
from app.ingest.chunk.types import Span

_EMPHASIS = re.compile(r"[*_`]+")


def clean_title(title: str) -> str:
    return " ".join(_EMPHASIS.sub("", title).split())[:120]


def breadcrumbs(structure: Structure) -> list[tuple[int, tuple[str, ...]]]:
    """(offset, breadcrumb) at every heading, in document order."""
    out, stack = [], []
    for h in structure.headings:
        while stack and stack[-1][0] >= h.level:
            stack.pop()
        stack.append((h.level, clean_title(h.title)))
        out.append((h.start, tuple(t for _, t in stack)))
    return out


def path_at(crumbs: list[tuple[int, tuple[str, ...]]], offset: int) -> tuple[str, ...]:
    """Breadcrumb of the section containing `offset` (for tiers that don't cut at headings)."""
    path: tuple[str, ...] = ()
    for start, crumb in crumbs:
        if start > offset:
            break
        path = crumb
    return path


def _common(a: tuple[str, ...], b: tuple[str, ...]) -> tuple[str, ...]:
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return a[:n]


def heading_spans(text: str, structure: Structure, size: int, overlap: int) -> list[Span]:
    crumbs = breadcrumbs(structure)
    if not crumbs:
        return []
    sections: list[Span] = []
    if text[: crumbs[0][0]].strip():
        sections.append(Span(0, crumbs[0][0], ()))
    pending: int | None = None  # start of heading-only sections waiting for their first child
    for i, (start, path) in enumerate(crumbs):
        end = crumbs[i + 1][0] if i + 1 < len(crumbs) else len(text)
        body = text[start:end].split("\n", 1)[1] if "\n" in text[start:end] else ""
        if not body.strip() and i + 1 < len(crumbs):
            # "## 1. Leave" directly followed by "### 1.1 …": attach the heading forward, never leave it dangling
            pending = start if pending is None else pending
            continue
        if text[start:end].strip():
            sections.append(Span(start if pending is None else pending, end, path))
        pending = None

    target = max(size // 2, 200)
    merged: list[Span] = []
    for sec in sections:
        if merged:
            cur = merged[-1]
            shared = _common(cur.path, sec.path)
            if (shared or not cur.path) and cur.end - cur.start < target and sec.end - cur.start <= size:
                merged[-1] = Span(cur.start, sec.end, shared if cur.path else sec.path[:1])
                continue
        merged.append(sec)

    out: list[Span] = []
    for sec in merged:
        if sec.end - sec.start <= size:
            s, e = sec.start, sec.end
            while s < e and text[s].isspace():
                s += 1
            while e > s and text[e - 1].isspace():
                e -= 1
            if e > s:
                out.append(Span(s, e, sec.path))
        else:
            out.extend(Span(s, e, sec.path) for s, e in split_range(text, sec.start, sec.end, size, overlap))
    return out
