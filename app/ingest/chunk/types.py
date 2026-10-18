"""Chunk types shared by every chunking tier.

Offset invariant (tested for every tier): `content[prefix_len:] == text[start_at:end_at]`, i.e. the *body*
is an exact slice of the normalized document, so neighbours can later be merged by offsets (Phase 5).
`prefix` is text carried into the chunk that is not at that position in the document — today only a
table's header row when a table is split across chunks (task 3.4).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Chunk:
    index: int
    content: str  # what the user / LLM sees: prefix + body
    start_at: int  # body offsets into the normalized document text
    end_at: int
    header_path: tuple[str, ...] = ()  # heading breadcrumb, e.g. ("Leave policy", "1. Annual leave")
    prefix_len: int = 0
    parent_index: int | None = None  # parent-child: index into ChunkResult.parents

    @property
    def body(self) -> str:
        return self.content[self.prefix_len :]

    @property
    def path_text(self) -> str:
        return " > ".join(self.header_path)


@dataclass(frozen=True)
class Span:
    """A candidate chunk before numbering: body offsets + breadcrumb."""

    start: int
    end: int
    path: tuple[str, ...] = ()


@dataclass
class TierAttempt:
    tier: str
    ok: bool
    reason: str = ""
    chunks: int = 0


@dataclass
class ChunkResult:
    chunks: list[Chunk]  # embedded units (children when parent-child is on)
    parents: list[Chunk] = field(default_factory=list)  # parent-child: sent to the LLM, not embedded
    tier: str = "fixed"
    attempts: list[TierAttempt] = field(default_factory=list)
    profile: dict = field(default_factory=dict)
    lang: str = "en"
    size_chars: int = 0
    overlap_chars: int = 0
    title: str = ""

    def index_text(self, chunk: Chunk, context_header: bool) -> str:
        from app.ingest.chunk.strategy import index_text

        return index_text(self.title, chunk.header_path, chunk.content) if context_header else chunk.content
