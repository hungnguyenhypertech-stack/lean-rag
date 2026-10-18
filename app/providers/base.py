"""Provider interfaces: LLM, Embedder, Reranker, WebSearch. Adapters live next to this file."""

from __future__ import annotations

import math
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Literal, Protocol

EmbedKind = Literal["query", "document"]
Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class ChatMessage:
    role: Role
    content: str


@dataclass(frozen=True)
class GenOptions:
    temperature: float | None = None  # None = provider default (some models reject sampling params)
    max_tokens: int | None = None
    thinking: bool = False
    stop: tuple[str, ...] = ()


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
        }


@dataclass
class StreamChunk:
    """One item from `LLM.stream`. Text deltas have `delta`; the final item has `done=True`."""

    delta: str = ""
    done: bool = False
    finish_reason: str | None = None  # normalized: stop | length | refusal | error | other
    usage: Usage | None = None


@dataclass
class Completion:
    text: str
    finish_reason: str | None
    usage: Usage = field(default_factory=Usage)

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"


class ProviderError(Exception):
    """Normalized provider failure. `kind` drives the doctor's hints and retry decisions."""

    def __init__(
        self,
        provider: str,
        kind: Literal["auth", "forbidden", "not_found", "timeout", "unreachable", "rate_limited", "bad_response", "server", "other"],
        message: str,
        status: int | None = None,
    ):
        super().__init__(f"[{provider}] {kind}: {message}")
        self.provider = provider
        self.kind = kind
        self.message = message
        self.status = status

    @property
    def retryable(self) -> bool:
        return self.kind in {"timeout", "unreachable", "rate_limited", "server"}


class LLM(Protocol):
    name: str
    model: str

    def stream(self, messages: list[ChatMessage], opts: GenOptions = GenOptions()) -> AsyncIterator[StreamChunk]: ...

    async def complete(self, messages: list[ChatMessage], opts: GenOptions = GenOptions()) -> Completion: ...

    async def aclose(self) -> None: ...


class Embedder(Protocol):
    name: str
    model: str

    async def embed(self, texts: list[str], kind: EmbedKind = "document") -> list[list[float]]: ...

    async def aclose(self) -> None: ...


@dataclass(frozen=True)
class RerankResult:
    index: int  # position in the input `docs`
    score: float  # in [0, 1]


class Reranker(Protocol):
    name: str
    model: str

    async def rerank(self, query: str, docs: list[str]) -> list[RerankResult]: ...

    async def aclose(self) -> None: ...


@dataclass(frozen=True)
class WebHit:
    """One web search result: a search-engine snippet, not the page itself (unverified, untrusted)."""

    title: str
    url: str
    content: str  # the engine's snippet
    engine: str = ""
    published_at: str | None = None  # as reported by the engine; not parsed
    score: float | None = None  # engine/aggregator score when available (not comparable to KB scores)


class WebSearch(Protocol):
    """Web search behind one small interface (self-hosted SearXNG today). Failures raise `ProviderError`."""

    name: str

    async def search(self, query: str, max_results: int = 5) -> list[WebHit]: ...

    async def aclose(self) -> None: ...


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def normalize_rerank_score(score: float) -> float:
    """Cross-encoders may return raw logits. Squash anything outside [0, 1] through a sigmoid
    so thresholds (Phase 5) mean the same thing for every backend."""
    return score if 0.0 <= score <= 1.0 else sigmoid(score)


def check_embedding_count(provider: str, texts: list[str], vectors: list[list[float]]) -> None:
    if len(vectors) != len(texts):
        raise ProviderError(
            provider, "bad_response", f"asked for {len(texts)} embeddings, got {len(vectors)}"
        )
