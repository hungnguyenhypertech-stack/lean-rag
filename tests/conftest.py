from __future__ import annotations

import asyncio
import math
import os
import re
import zlib
from collections.abc import AsyncIterator

import asyncpg
import pytest

from app.providers.base import ChatMessage, Completion, GenOptions, RerankResult, StreamChunk, Usage, WebHit


def _import_without_env_leak() -> None:
    """markitdown → magika calls `load_dotenv()` at import, copying `.env` into `os.environ`; tests that build
    `Settings(_env_file=None)` would then see the developer's `.env` depending on test order. Import it once
    here and drop exactly the keys it added."""
    before = set(os.environ)
    try:
        import markitdown  # noqa: F401
    except ImportError:
        return
    for key in set(os.environ) - before:
        del os.environ[key]


_import_without_env_leak()

ADMIN_DSN = os.environ.get("TEST_ADMIN_DATABASE_URL", "postgresql://leanrag:leanrag@localhost:5433/leanrag")
TEST_DSN = os.environ.get("TEST_DATABASE_URL", "postgresql://leanrag:leanrag@localhost:5433/leanrag_test")


class FakeLLM:
    """Streams `text` word by word. `delay` slows each delta (for stop/resume tests)."""

    name = "fake"

    def __init__(self, model: str = "fake-llm", text: str = "pong", fail: Exception | None = None, delay: float = 0.0,
                 finish_reason: str = "stop", done_twice: bool = False):  # fmt: skip
        self.model = model
        self.text = text
        self.fail = fail
        self.delay = delay
        self.finish_reason = finish_reason
        self.done_twice = done_twice
        self.calls: list[list[ChatMessage]] = []

    async def stream(self, messages, opts: GenOptions = GenOptions()) -> AsyncIterator[StreamChunk]:
        self.calls.append(messages)
        if self.fail:
            raise self.fail
        words = self.text.split(" ")
        for i, word in enumerate(words):
            if self.delay:
                await asyncio.sleep(self.delay)
            yield StreamChunk(delta=word + ("" if i == len(words) - 1 else " "))
        yield StreamChunk(done=True, finish_reason=self.finish_reason, usage=Usage(10, 5))
        if self.done_twice:
            yield StreamChunk(done=True, finish_reason="stop", usage=Usage(99, 99))

    async def complete(self, messages, opts: GenOptions = GenOptions()) -> Completion:
        self.calls.append(messages)
        if self.fail:
            raise self.fail
        return Completion(text=self.text, finish_reason="stop")

    async def aclose(self) -> None:
        pass


_TOKEN = re.compile(r"\w+", re.UNICODE)


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder: texts sharing words are close."""

    name = "fake"

    def __init__(self, dim: int = 64, fail: Exception | None = None):
        self.model = f"fake-embed-{dim}"
        self.dim = dim
        self.fail = fail

    async def embed(self, texts, kind="document"):
        if self.fail:
            raise self.fail
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for tok in _TOKEN.findall(t.lower()):
                v[zlib.crc32(tok.encode()) % self.dim] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n if n else 0.0 for x in v] if any(v) else [1.0] + [0.0] * (self.dim - 1))
        return out

    async def aclose(self) -> None:
        pass


class FakeReranker:
    name = "fake"
    model = "fake-rerank"

    async def rerank(self, query, docs):
        return [RerankResult(index=i, score=1.0 / (i + 1)) for i in range(len(docs))]

    async def aclose(self) -> None:
        pass


class FakeWebSearch:
    """Returns `hits` (default: two results). `fail` raises, `delay` sleeps first (timeouts / parallelism)."""

    name = "fake_web"

    def __init__(self, hits: list[WebHit] | None = None, fail: Exception | None = None, delay: float = 0.0):
        self.hits = hits if hits is not None else [
            WebHit(title="Leave law 2026", url="https://gov.example/leave", content="Workers get 12 paid leave days.", engine="bing", score=1.5),
            WebHit(title="HR blog", url="https://blog.example/hr", content="Some firms give 15 days.", engine="ddg"),
        ]  # fmt: skip
        self.fail = fail
        self.delay = delay
        self.queries: list[str] = []

    async def search(self, query: str, max_results: int = 5) -> list[WebHit]:
        self.queries.append(query)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail:
            raise self.fail
        return self.hits[:max_results]

    async def aclose(self) -> None:
        pass


async def ensure_test_database() -> None:
    admin = await asyncpg.connect(ADMIN_DSN, timeout=3)
    try:
        exists = await admin.fetchval("SELECT 1 FROM pg_database WHERE datname = 'leanrag_test'")
        if not exists:
            await admin.execute("CREATE DATABASE leanrag_test")
    finally:
        await admin.close()


async def reset_test_database() -> None:
    from app.store.migrate import migrate

    await ensure_test_database()
    await migrate(TEST_DSN)
    conn = await asyncpg.connect(TEST_DSN)
    try:
        await conn.execute("TRUNCATE knowledge_bases, documents, chunks, jobs, sessions, messages CASCADE")
    finally:
        await conn.close()


@pytest.fixture
async def pg() -> AsyncIterator[asyncpg.Connection]:
    """A connection to the (isolated) test database with migrations applied; skipped if Postgres is down."""
    try:
        await reset_test_database()
        conn = await asyncpg.connect(TEST_DSN, timeout=3)
    except (OSError, asyncpg.PostgresError) as e:
        pytest.skip(f"Postgres not available ({e!r}); run `make db-up`")
    try:
        yield conn
    finally:
        await conn.close()
