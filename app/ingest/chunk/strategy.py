"""Tiered chunking (Phase 3; port of WeKnora `chunker/strategy.go`): profile → try tiers best-first →
validate each → fall through on rejection. `fixed` (the Phase 1 chunker) is the final safety net and is
accepted even if the validator would reject it, so a document always gets chunks.

Tiers: `heading` (sections + breadcrumbs) · `recursive` (paragraph → line → sentence …) · `fixed`.
Post-processing for `heading`/`recursive`: a chunk that starts inside a Markdown table gets the table's
header row as a prefix (task 3.4). Parent-child (task 3.6): the winning tier runs at the parent size, then
each parent is split recursively at the child size; children are embedded, parents go to the LLM.

`index_text` (task 3.7) is what gets embedded (and keyword-indexed in Phase 4): with `context_header` on,
document title + breadcrumb + content; otherwise exactly `content`.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import PurePath
from typing import Any

from app.ingest.chunk.fixed import chunk_fixed
from app.ingest.chunk.heading import breadcrumbs, clean_title, heading_spans, path_at
from app.ingest.chunk.profiler import profile, select_tiers
from app.ingest.chunk.recursive import recursive_spans, split_range
from app.ingest.chunk.structure import Structure, scan
from app.ingest.chunk.tokens import chars_for_tokens, document_language
from app.ingest.chunk.types import Chunk, ChunkResult, Span, TierAttempt
from app.ingest.chunk.validator import validate

STRATEGIES = ("fixed", "recursive", "heading", "auto")
_H1 = re.compile(r"^#[ \t]+(.+?)[ \t#]*$", re.MULTILINE)


@dataclass(frozen=True)
class ChunkConfig:
    strategy: str = "fixed"
    size: int = 800  # chars (used when size_tokens == 0)
    overlap: int = 100  # chars; with size_tokens, the same overlap/size ratio is kept
    size_tokens: int = 0  # > 0: target size in tokens, converted with the document's chars-per-token
    parent_child: bool = False
    child_tokens: int = 384
    parent_tokens: int = 2048
    table_header: bool = True
    context_header: bool = False
    ratios: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_settings(cls, s: Any) -> ChunkConfig:
        return cls(
            strategy=s.chunk_strategy, size=s.chunk_size, overlap=s.chunk_overlap, size_tokens=s.chunk_size_tokens,
            parent_child=s.chunk_parent_child, child_tokens=s.chunk_child_tokens, parent_tokens=s.chunk_parent_tokens,
            table_header=s.chunk_table_header, context_header=s.chunk_context_header,
            ratios={"vi": s.chunk_chars_per_token_vi, "en": s.chunk_chars_per_token_en},
        )  # fmt: skip

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def document_title(text: str, filename: str | None) -> str:
    m = _H1.search(text[:2000])
    if m:
        return clean_title(m.group(1))
    return PurePath(filename).stem if filename else ""


def index_text(title: str, path: tuple[str, ...], content: str) -> str:
    head = []
    if title and (not path or path[0] != title):
        head.append(title)
    if path:
        head.append(" > ".join(path))
    return ("\n".join(head) + "\n\n" + content) if head else content


def _table_prefix(structure: Structure, start: int) -> str:
    for t in structure.tables:
        if t.body_start <= start < t.end:
            return t.header
    return ""


def _to_chunks(text: str, spans: list[Span], structure: Structure, carry: bool) -> list[Chunk]:
    out = []
    for s in spans:
        prefix = _table_prefix(structure, s.start) if carry else ""
        out.append(Chunk(len(out), prefix + text[s.start : s.end], s.start, s.end, s.path, len(prefix)))
    return out


def _run_tier(tier: str, text: str, structure: Structure, size: int, overlap: int) -> list[Span]:
    crumbs = breadcrumbs(structure)
    if tier == "heading":
        return heading_spans(text, structure, size, overlap)
    if tier == "recursive":
        spans = recursive_spans(text, size, overlap)
    else:
        spans = [Span(c.start_at, c.end_at) for c in chunk_fixed(text, size=size, overlap=overlap)]
    return [Span(s.start, s.end, path_at(crumbs, s.start)) for s in spans]


def _sizes(cfg: ChunkConfig, lang: str) -> tuple[int, int]:
    if cfg.size_tokens > 0:
        size = max(chars_for_tokens(cfg.size_tokens, lang, cfg.ratios), 50)
        overlap = int(size * cfg.overlap / cfg.size) if cfg.size else 0
        return size, overlap
    return cfg.size, cfg.overlap


def _choose(text: str, structure: Structure, tiers: list[str], size: int, overlap: int, carry: bool,
            attempts: list[TierAttempt]) -> tuple[str, list[Chunk]]:  # fmt: skip
    chunks: list[Chunk] = []
    for i, tier in enumerate(tiers):
        chunks = _to_chunks(text, _run_tier(tier, text, structure, size, overlap), structure, carry and tier != "fixed")
        ok, reason = validate([len(c.content) for c in chunks], len(text), size)
        last = i == len(tiers) - 1
        attempts.append(TierAttempt(tier, ok or (last and bool(chunks)), reason if not ok else "", len(chunks)))
        if ok or (last and chunks):
            return tier, chunks
    return tiers[-1], chunks


def chunk_document(text: str, cfg: ChunkConfig, filename: str | None = None) -> ChunkResult:
    if cfg.strategy not in STRATEGIES:
        raise ValueError(f"unknown chunk strategy {cfg.strategy!r}; use one of {STRATEGIES}")
    lang = document_language(text)
    structure = scan(text)
    prof = profile(text, structure, lang)
    tiers = select_tiers(prof, cfg.strategy)
    attempts: list[TierAttempt] = []
    title = document_title(text, filename)

    if not cfg.parent_child:
        size, overlap = _sizes(cfg, lang)
        tier, chunks = _choose(text, structure, tiers, size, overlap, cfg.table_header, attempts)
        return ChunkResult(chunks, [], tier, attempts, prof.as_dict(), lang, size, overlap, title)

    parent_size = max(chars_for_tokens(cfg.parent_tokens, lang, cfg.ratios), 200)
    child_size = max(chars_for_tokens(cfg.child_tokens, lang, cfg.ratios), 50)
    child_overlap = child_size // 5
    # Parents don't overlap (children already overlap inside a parent); overlapping parents would duplicate children.
    tier, parent_chunks = _choose(text, structure, tiers, parent_size, 0, cfg.table_header, attempts)
    parents: list[Chunk] = []
    children: list[Chunk] = []
    for p in parent_chunks:
        spans = split_range(text, p.start_at, p.end_at, child_size, child_overlap)
        single = len(spans) == 1 and spans[0] == (p.start_at, p.end_at)
        parent_index = None
        if not single:
            parent_index = len(parents)
            parents.append(Chunk(len(parents), p.content, p.start_at, p.end_at, p.header_path, p.prefix_len))
        for s, e in spans:
            prefix = _table_prefix(structure, s) if cfg.table_header else ""
            children.append(Chunk(len(children), prefix + text[s:e], s, e, p.header_path, len(prefix), parent_index))
    return ChunkResult(children, parents, tier, attempts, prof.as_dict(), lang, child_size, child_overlap, title)
