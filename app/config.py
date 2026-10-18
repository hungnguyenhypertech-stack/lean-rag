"""Settings loaded from the environment / `.env` (nested keys use `__`, e.g. `EMBED__MODEL`)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

from pydantic import BaseModel, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMSettings(BaseModel):
    kind: Literal["openai_compat", "anthropic"] = "openai_compat"
    base_url: str = ""  # empty → per-kind default (Ollama for openai_compat, api.anthropic.com for anthropic)
    model: str = "gemma4:e4b"
    api_key: str = ""
    timeout_s: float = 120.0
    max_tokens: int = 4096
    # openai_compat only: merged into every request / only when thinking is off.
    # Ollama: LLM__NO_THINK_BODY='{"reasoning_effort": "none"}'
    # vLLM (Qwen3 etc.): LLM__NO_THINK_BODY='{"chat_template_kwargs": {"enable_thinking": false}}'
    extra_body: dict[str, Any] = {}
    no_think_body: dict[str, Any] = {}


class EmbedSettings(BaseModel):
    kind: Literal["openai_compat"] = "openai_compat"
    base_url: str = "http://localhost:11434/v1"
    model: str = "nomic-embed-text"
    api_key: str = ""
    timeout_s: float = 60.0
    batch_size: int = 32
    # Asymmetric models: either a text prefix (e5 / nomic) ...
    query_prefix: str = ""
    document_prefix: str = ""
    # ... or a request field (Cohere / Voyage / Jina `input_type`).
    input_type_field: str = ""
    input_type_query: str = "query"
    input_type_document: str = "document"


class RerankSettings(BaseModel):
    kind: Literal["tei", "cohere"] = "tei"
    base_url: str = ""  # empty = reranking disabled
    model: str = ""
    api_key: str = ""
    timeout_s: float = 30.0

    @property
    def enabled(self) -> bool:
        return bool(self.base_url)


class WebSearchSettings(BaseModel):
    """Self-hosted SearXNG. Per request (`web_search: true`) and off unless `base_url` is set."""

    base_url: str = ""  # empty = web search disabled; e.g. http://localhost:8888 (`make searxng-up`)
    max_results: int = 5
    timeout_s: float = 8.0  # hard bound on one search, network included
    blocked_domains: str = ""  # comma-separated; a domain also blocks its subdomains

    @field_validator("base_url")
    @classmethod
    def _check_base_url(cls, v: str) -> str:
        if not v.strip():
            return ""
        from app.providers.searxng import validate_base_url

        return validate_base_url(v)

    @property
    def enabled(self) -> bool:
        return bool(self.base_url)

    @property
    def blocked_domain_list(self) -> list[str]:
        return [d.strip() for d in self.blocked_domains.split(",") if d.strip()]


class RewriteSettings(BaseModel):
    """Query rewriter (small LLM). Today its output feeds only the web query (`for_kb=false`)."""

    enabled: bool = True
    for_kb: bool = False  # also use the rewritten query for KB search — keep off until Phase 2 can measure it
    max_tokens: int = 150
    temperature: float = 0.3
    timeout_s: float = 10.0  # rewrite slower than this → original question


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_nested_delimiter="__", extra="ignore", env_file_encoding="utf-8"
    )

    database_url: str = "postgresql://leanrag:leanrag@localhost:5433/leanrag"
    upload_dir: str = "data/uploads"
    max_upload_mb: int = 50
    log_level: str = "INFO"
    log_file: str = "data/logs/lean-rag.log"  # JSON lines, rotated at 5 MB × 3; empty = no file
    log_buffer_size: int = 2000  # records kept in memory for the in-app Logs panel
    debug_endpoints: bool = True  # GET /debug/logs; turn off (or put behind auth) outside dev
    default_language: str = "vi"

    # Ingestion — chunking (Phase 3; app/ingest/chunk/strategy.py). Changing any of these needs `make eval`
    # (harness rule 1) and only affects documents indexed afterwards.
    # Defaults chosen by Lab 3 (labs/03-chunking.md): auto tiers + parent-child 128/512 tokens + context header.
    chunk_strategy: Literal["fixed", "recursive", "heading", "auto"] = "auto"
    chunk_size: int = 800  # chars
    chunk_overlap: int = 100  # chars
    chunk_size_tokens: int = 0  # > 0: size in tokens instead (per-document chars-per-token below)
    chunk_parent_child: bool = True  # embed small children, send their parent section to the LLM
    chunk_child_tokens: int = 128
    chunk_parent_tokens: int = 512
    chunk_table_header: bool = True  # repeat a table's header row in chunks that start mid-table
    chunk_context_header: bool = True  # embed "title > header path" + content instead of content alone
    # Calibrated for the default local embedder (nomic-embed-text, BERT WordPiece) — `make lab3`.
    chunk_chars_per_token_vi: float = 2.4
    chunk_chars_per_token_en: float = 4.2
    worker_concurrency: int = 2
    run_worker_in_process: bool = True  # dev convenience; docker compose runs a separate worker

    # Retrieval & chat
    retrieval_top_k: int = 5
    candidate_pool: int = 100  # hnsw.ef_search
    min_score: float = 0.0  # cosine floor; below it a hit is dropped (Phase 5 replaces with rerank thresholds)
    history_turns: int = 3
    history_answer_chars: int = 1500
    event_log_ttl_s: int = 600  # keep finished event logs in memory this long for late resumers

    llm: LLMSettings = LLMSettings()
    small_llm: LLMSettings = LLMSettings(model="")  # empty model → reuse `llm`
    embed: EmbedSettings = EmbedSettings()
    rerank: RerankSettings = RerankSettings()
    web_search: WebSearchSettings = WebSearchSettings()
    rewrite: RewriteSettings = RewriteSettings()

    @property
    def effective_small_llm(self) -> LLMSettings:
        return self.small_llm if self.small_llm.model else self.llm


@lru_cache
def get_settings() -> Settings:
    return Settings()
