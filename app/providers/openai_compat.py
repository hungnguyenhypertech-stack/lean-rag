"""OpenAI-compatible adapters (OpenAI, Ollama `/v1`, vLLM, TEI, LiteLLM …) over plain httpx.

Also hosts the two rerank wire formats: TEI (`POST /rerank`) and Cohere/Jina/Voyage-style
(`POST /rerank` with `model`, `query`, `documents`, `top_n`).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.providers.base import (
    ChatMessage,
    Completion,
    EmbedKind,
    GenOptions,
    ProviderError,
    RerankResult,
    StreamChunk,
    Usage,
    check_embedding_count,
    normalize_rerank_score,
)

_FINISH = {"stop": "stop", "length": "length", "max_tokens": "length", "content_filter": "refusal"}


def _headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def map_http_error(provider: str, exc: Exception) -> ProviderError:
    """Translate httpx failures into a `ProviderError` with a stable `kind`."""
    if isinstance(exc, ProviderError):
        return exc
    if isinstance(exc, httpx.TimeoutException):
        return ProviderError(provider, "timeout", str(exc) or "request timed out")
    if isinstance(exc, httpx.ConnectError):
        return ProviderError(provider, "unreachable", str(exc) or "connection refused")
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        try:
            body = exc.response.text[:300]
        except httpx.ResponseNotRead:
            body = ""
        kind = {401: "auth", 403: "forbidden", 404: "not_found", 429: "rate_limited"}.get(status)
        if kind is None:
            kind = "server" if status >= 500 else "other"
        return ProviderError(provider, kind, f"HTTP {status}: {body}", status=status)  # type: ignore[arg-type]
    if isinstance(exc, httpx.HTTPError):
        return ProviderError(provider, "unreachable", str(exc))
    if isinstance(exc, (json.JSONDecodeError, KeyError, TypeError, IndexError)):
        return ProviderError(provider, "bad_response", f"unexpected response shape: {exc!r}")
    return ProviderError(provider, "other", repr(exc))


def _usage(u: dict[str, Any] | None) -> Usage | None:
    if not u:
        return None
    details = u.get("prompt_tokens_details") or {}
    return Usage(
        input_tokens=u.get("prompt_tokens", 0) or 0,
        output_tokens=u.get("completion_tokens", 0) or 0,
        cache_read_tokens=details.get("cached_tokens", 0) or 0,
    )


class OpenAICompatLLM:
    name = "openai_compat"

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout_s: float = 120.0,
        max_tokens: int = 4096,
        extra_body: dict[str, Any] | None = None,
        no_think_body: dict[str, Any] | None = None,
        client: httpx.AsyncClient | None = None,
    ):
        self.model = model
        self.default_max_tokens = max_tokens
        self.extra_body = extra_body or {}
        self.no_think_body = no_think_body or {}
        self._client = client or httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers=_headers(api_key),
            timeout=httpx.Timeout(timeout_s, connect=10.0),
        )

    def _body(self, messages: list[ChatMessage], opts: GenOptions, stream: bool) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "max_tokens": opts.max_tokens or self.default_max_tokens,
            "stream": stream,
            **self.extra_body,
        }
        if opts.temperature is not None:
            body["temperature"] = opts.temperature
        if opts.stop:
            body["stop"] = list(opts.stop)
        if not opts.thinking:
            body.update(self.no_think_body)
        if stream:
            body["stream_options"] = {"include_usage": True}
        return body

    async def stream(
        self, messages: list[ChatMessage], opts: GenOptions = GenOptions()
    ) -> AsyncIterator[StreamChunk]:
        finish: str | None = None
        usage: Usage | None = None
        try:
            async with self._client.stream(
                "POST", "/chat/completions", json=self._body(messages, opts, stream=True)
            ) as resp:
                if resp.status_code >= 400:
                    await resp.aread()
                    resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break  # some servers send [DONE] more than once; stop at the first
                    event = json.loads(data)
                    usage = _usage(event.get("usage")) or usage
                    for choice in event.get("choices") or []:
                        delta = (choice.get("delta") or {}).get("content")
                        if delta:
                            yield StreamChunk(delta=delta)
                        if choice.get("finish_reason"):
                            finish = _FINISH.get(choice["finish_reason"], "other")
        except Exception as e:  # noqa: BLE001 — normalized below
            raise map_http_error(self.name, e) from e
        yield StreamChunk(done=True, finish_reason=finish or "stop", usage=usage)

    async def complete(self, messages: list[ChatMessage], opts: GenOptions = GenOptions()) -> Completion:
        try:
            resp = await self._client.post(
                "/chat/completions", json=self._body(messages, opts, stream=False)
            )
            resp.raise_for_status()
            data = resp.json()
            choice = data["choices"][0]
            return Completion(
                text=choice["message"].get("content") or "",
                finish_reason=_FINISH.get(choice.get("finish_reason") or "stop", "other"),
                usage=_usage(data.get("usage")) or Usage(),
            )
        except Exception as e:  # noqa: BLE001
            raise map_http_error(self.name, e) from e

    async def aclose(self) -> None:
        await self._client.aclose()


class OpenAICompatEmbedder:
    name = "openai_compat"

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout_s: float = 60.0,
        batch_size: int = 32,
        query_prefix: str = "",
        document_prefix: str = "",
        input_type_field: str = "",
        input_type_query: str = "query",
        input_type_document: str = "document",
        client: httpx.AsyncClient | None = None,
    ):
        self.model = model
        self.batch_size = max(1, batch_size)
        self.prefix = {"query": query_prefix, "document": document_prefix}
        self.input_type_field = input_type_field
        self.input_type = {"query": input_type_query, "document": input_type_document}
        self._client = client or httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers=_headers(api_key),
            timeout=httpx.Timeout(timeout_s, connect=10.0),
        )

    async def embed(self, texts: list[str], kind: EmbedKind = "document") -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            body: dict[str, Any] = {
                "model": self.model,
                "input": [self.prefix[kind] + t for t in batch],
            }
            if self.input_type_field:
                body[self.input_type_field] = self.input_type[kind]
            try:
                resp = await self._client.post("/embeddings", json=body)
                resp.raise_for_status()
                items = sorted(resp.json()["data"], key=lambda d: d.get("index", 0))
                vectors = [d["embedding"] for d in items]
            except Exception as e:  # noqa: BLE001
                raise map_http_error(self.name, e) from e
            check_embedding_count(self.name, batch, vectors)
            out.extend(vectors)
        check_embedding_count(self.name, texts, out)
        return out

    async def aclose(self) -> None:
        await self._client.aclose()


class HttpReranker:
    """`kind="tei"`: TEI/Infinity `POST /rerank {query, texts}` → `[{index, score}]`.
    `kind="cohere"`: Cohere/Jina/Voyage `POST /rerank {model, query, documents}` → `{results: [{index, relevance_score}]}`."""

    def __init__(
        self,
        kind: str,
        base_url: str,
        model: str = "",
        api_key: str = "",
        timeout_s: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ):
        self.name = f"rerank_{kind}"
        self.kind = kind
        self.model = model
        self._client = client or httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers=_headers(api_key),
            timeout=httpx.Timeout(timeout_s, connect=5.0),
        )

    async def rerank(self, query: str, docs: list[str]) -> list[RerankResult]:
        if not docs:
            return []
        try:
            if self.kind == "tei":
                resp = await self._client.post(
                    "/rerank", json={"query": query, "texts": docs, "raw_scores": False}
                )
                resp.raise_for_status()
                rows = [(r["index"], r["score"]) for r in resp.json()]
            else:
                body = {"model": self.model, "query": query, "documents": docs, "top_n": len(docs)}
                resp = await self._client.post("/rerank", json=body)
                resp.raise_for_status()
                data = resp.json()
                rows = [(r["index"], r["relevance_score"]) for r in data.get("results", data.get("data", []))]
        except Exception as e:  # noqa: BLE001
            raise map_http_error(self.name, e) from e
        results = [RerankResult(index=i, score=normalize_rerank_score(float(s))) for i, s in rows]
        if any(r.index < 0 or r.index >= len(docs) for r in results):
            raise ProviderError(self.name, "bad_response", "rerank index out of range")
        return sorted(results, key=lambda r: (-r.score, r.index))

    async def aclose(self) -> None:
        await self._client.aclose()
