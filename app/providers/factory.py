"""Build providers from settings. One place decides which adapter serves which role."""

from __future__ import annotations

from dataclasses import dataclass

from app.config import EmbedSettings, LLMSettings, RerankSettings, Settings, WebSearchSettings
from app.providers.anthropic_llm import AnthropicLLM
from app.providers.base import LLM, Embedder, Reranker, WebSearch
from app.providers.openai_compat import HttpReranker, OpenAICompatEmbedder, OpenAICompatLLM
from app.providers.searxng import SearxngWebSearch

OLLAMA_V1 = "http://localhost:11434/v1"


def build_llm(cfg: LLMSettings, fallback_base_url: str = "") -> LLM:
    if cfg.kind == "anthropic":
        return AnthropicLLM(
            model=cfg.model,
            api_key=cfg.api_key,
            base_url=cfg.base_url,
            timeout_s=cfg.timeout_s,
            max_tokens=cfg.max_tokens,
        )
    return OpenAICompatLLM(
        base_url=cfg.base_url or fallback_base_url or OLLAMA_V1,
        model=cfg.model,
        api_key=cfg.api_key,
        timeout_s=cfg.timeout_s,
        max_tokens=cfg.max_tokens,
        extra_body=cfg.extra_body,
        no_think_body=cfg.no_think_body,
    )


def build_embedder(cfg: EmbedSettings) -> Embedder:
    return OpenAICompatEmbedder(
        base_url=cfg.base_url,
        model=cfg.model,
        api_key=cfg.api_key,
        timeout_s=cfg.timeout_s,
        batch_size=cfg.batch_size,
        query_prefix=cfg.query_prefix,
        document_prefix=cfg.document_prefix,
        input_type_field=cfg.input_type_field,
        input_type_query=cfg.input_type_query,
        input_type_document=cfg.input_type_document,
    )


def build_reranker(cfg: RerankSettings) -> Reranker | None:
    if not cfg.enabled:
        return None
    return HttpReranker(
        kind=cfg.kind, base_url=cfg.base_url, model=cfg.model, api_key=cfg.api_key, timeout_s=cfg.timeout_s
    )


def build_web_search(cfg: WebSearchSettings) -> WebSearch | None:
    if not cfg.enabled:
        return None
    return SearxngWebSearch(cfg.base_url, timeout_s=cfg.timeout_s, blocked_domains=cfg.blocked_domain_list)


@dataclass
class Providers:
    llm: LLM
    small_llm: LLM
    embedder: Embedder
    reranker: Reranker | None
    web_search: WebSearch | None = None  # None = web search not configured (WEB_SEARCH__BASE_URL empty)

    @classmethod
    def from_settings(cls, s: Settings) -> Providers:
        llm = build_llm(s.llm)
        if s.small_llm.model:
            same_kind = s.small_llm.kind == s.llm.kind
            small = build_llm(s.small_llm, fallback_base_url=s.llm.base_url if same_kind else "")
        else:
            small = llm
        return cls(
            llm=llm, small_llm=small, embedder=build_embedder(s.embed), reranker=build_reranker(s.rerank),
            web_search=build_web_search(s.web_search),
        )  # fmt: skip

    async def aclose(self) -> None:
        await self.llm.aclose()
        if self.small_llm is not self.llm:
            await self.small_llm.aclose()
        await self.embedder.aclose()
        if self.reranker:
            await self.reranker.aclose()
        if self.web_search:
            await self.web_search.aclose()
