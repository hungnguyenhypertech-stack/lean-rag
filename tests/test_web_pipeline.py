"""Feature W without Postgres: web search stage, KB ∥ web fan-out, references, API guard, settings."""

from __future__ import annotations

import asyncio
import logging
import unicodedata

import httpx
import pytest

from app.api.errors import AppError
from app.config import Settings, WebSearchSettings
from app.main import create_app
from app.pipeline.citations import CitationFilter
from app.pipeline.core import ChatContext
from app.pipeline.runner import default_pipeline
from app.pipeline.stages.prompt import References
from app.pipeline.stages.rewrite import Rewrite
from app.pipeline.stages.search import VectorSearch
from app.pipeline.stages.web_search import ParallelSearch, WebSearchStage
from app.providers.base import ProviderError, WebHit
from app.providers.factory import Providers
from app.store.search import Hit
from tests.conftest import TEST_DSN, FakeEmbedder, FakeLLM, FakeWebSearch


def kb_hit(n: int) -> Hit:
    return Hit(chunk_id=f"c{n}", document_id="d", filename="policy.md", chunk_index=n, content=f"kb {n}", start_at=0, end_at=1, score=0.8)


class FakeKB:
    """Stands in for VectorSearch (which needs Postgres): same events, same trace fields."""

    name = "search"

    def __init__(self, hits: list[Hit] | None = None, fail: Exception | None = None, delay: float = 0.02):
        self.hits = [kb_hit(1), kb_hit(2)] if hits is None else hits
        self.fail = fail
        self.delay = delay
        self.queries: list[str] = []

    async def run(self, ctx, emit):
        await emit("status", {"stage": "searching", "state": "running"})
        self.queries.append(ctx.search_query or ctx.question)
        await asyncio.sleep(self.delay)
        if self.fail:
            raise self.fail
        ctx.hits = list(self.hits)
        if ctx.trace:
            ctx.trace.input_count, ctx.trace.output_count = 1, len(ctx.hits)
        await emit("status", {"stage": "searching", "state": "done", "count": len(ctx.hits)})


class P:
    def __init__(self, web=None, small_llm=None):
        self.web_search = web
        self.small_llm = small_llm or FakeLLM(text='{"query": "leave law 2026"}')


def make_ctx(web=None, small_llm=None, question="What does the 2026 law say about leave?", **settings) -> ChatContext:
    return ChatContext(
        settings=Settings(_env_file=None, **settings), providers=P(web, small_llm), kb_id="k", session_id="s",  # type: ignore[arg-type]
        message_id="m", question=question, web_search=True,
    )  # fmt: skip


class Recorder:
    def __init__(self):
        self.events: list[tuple[str, dict]] = []

    async def __call__(self, t, d):
        self.events.append((t, d))

    def statuses(self):
        return [(d["stage"], d["state"]) for t, d in self.events if t == "status"]


async def run_pipeline_stage(stage, ctx, emit):
    from app.pipeline.core import Builder

    await Builder().add(stage).build().run(ctx, emit)


# ---- WebSearch stage -------------------------------------------------------------------------------


async def test_web_stage_ok_normalizes_and_reports():
    decomposed = unicodedata.normalize("NFD", "Nghề phép")
    assert decomposed != "Nghề phép"
    web = FakeWebSearch(hits=[WebHit(title=decomposed, url="https://a.example", content=f"  {decomposed}  text ", engine="bing", score=1.0)])
    ctx, rec = make_ctx(web), Recorder()
    ctx.web_query = "leave law"
    await run_pipeline_stage(WebSearchStage(), ctx, rec)
    assert web.queries == ["leave law"]
    assert ctx.web_hits[0].title == "Nghề phép" and ctx.web_hits[0].content == "Nghề phép text"
    assert rec.statuses() == [("web_searching", "running"), ("web_searching", "done")]
    assert rec.events[-1][1]["count"] == 1 and "degraded" not in rec.events[-1][1]
    assert ctx.degraded == []


@pytest.mark.parametrize(
    "web,why",
    [
        (FakeWebSearch(fail=ProviderError("searxng", "unreachable", "refused")), "unreachable"),
        (FakeWebSearch(fail=ProviderError("searxng", "forbidden", "403")), "forbidden"),
        (FakeWebSearch(delay=1), "timeout"),
        (FakeWebSearch(fail=RuntimeError("bug")), "error (RuntimeError)"),
        (None, "not configured"),
    ],
)
async def test_web_stage_degrades_never_raises(web, why):
    ctx, rec = make_ctx(web, web_search=WebSearchSettings(base_url="http://sx", timeout_s=0.05)), Recorder()
    await run_pipeline_stage(WebSearchStage(), ctx, rec)
    assert ctx.web_hits == [] and ctx.degraded == [f"web search: {why}"]
    assert rec.events[-1][1] == {**rec.events[-1][1], "state": "done", "count": 0, "degraded": f"web search: {why}"}


async def test_web_stage_falls_back_to_scrubbed_question():
    web = FakeWebSearch()
    ctx = make_ctx(web, question="leave rules, reply to me@corp.vn")
    await run_pipeline_stage(WebSearchStage(), ctx, Recorder())
    assert web.queries == ["leave rules, reply to"]


# ---- ParallelSearch --------------------------------------------------------------------------------


async def test_parallel_search_runs_kb_and_web_concurrently_with_own_traces(caplog):
    caplog.set_level(logging.INFO, logger="trace")
    kb, web = FakeKB(delay=0.05), FakeWebSearch(delay=0.05)
    ctx, rec = make_ctx(web), Recorder()
    t0 = asyncio.get_running_loop().time()
    await run_pipeline_stage(ParallelSearch(kb=kb), ctx, rec)
    assert asyncio.get_running_loop().time() - t0 < 0.095  # not 0.05 + 0.05 sequentially
    st = rec.statuses()
    # both branches start before either finishes
    assert st.index(("web_searching", "running")) < st.index(("searching", "done"))
    assert st.index(("searching", "running")) < st.index(("web_searching", "done"))
    assert kb.queries == ["What does the 2026 law say about leave?"]  # KB search uses the original question
    assert web.queries == ["leave law 2026"]  # web search uses the rewrite
    assert len(ctx.hits) == 2 and len(ctx.web_hits) == 2

    traces = {r.fields["stage"]: r.fields for r in caplog.records if r.name == "trace"}
    assert set(traces) == {"chat.search", "chat.rewrite", "chat.web_search", "chat.parallel_search"}
    assert traces["chat.search"]["output_count"] == 2 and traces["chat.web_search"]["output_count"] == 2
    assert traces["chat.rewrite"]["rewritten"] is True
    assert traces["chat.parallel_search"]["kb_count"] == 2 and traces["chat.parallel_search"]["web_count"] == 2
    assert all(t["message_id"] == "m" for t in traces.values())
    assert ctx.trace is None  # the Pipeline cleared its slot; sub-stages never touched it


async def test_parallel_search_web_failure_keeps_kb():
    web = FakeWebSearch(fail=ProviderError("searxng", "timeout", "slow"))
    ctx, rec = make_ctx(web, small_llm=FakeLLM(text="garbage")), Recorder()
    await run_pipeline_stage(ParallelSearch(kb=FakeKB()), ctx, rec)
    assert len(ctx.hits) == 2 and ctx.web_hits == []
    assert ctx.degraded == ["rewrite: no JSON object → original question", "web search: timeout"]
    assert web.queries == ["What does the 2026 law say about leave?"]


async def test_parallel_search_kb_failure_raises_and_cancels_web():
    from app.api.errors import ProviderUnavailable

    web = FakeWebSearch(delay=5)
    ctx = make_ctx(web, web_search=WebSearchSettings(base_url="http://sx", timeout_s=10))
    boom = ProviderUnavailable("embedder down", type="provider.embedding_unavailable")
    t0 = asyncio.get_running_loop().time()
    with pytest.raises(ProviderUnavailable):
        await run_pipeline_stage(ParallelSearch(kb=FakeKB(fail=boom, delay=0)), ctx, Recorder())
    assert asyncio.get_running_loop().time() - t0 < 1  # did not wait for the slow web search


async def test_parallel_search_rewrite_for_kb_runs_first():
    kb, web = FakeKB(), FakeWebSearch()
    ctx = make_ctx(web, rewrite={"for_kb": True})
    await run_pipeline_stage(ParallelSearch(kb=kb), ctx, Recorder())
    assert kb.queries == ["leave law 2026"] and web.queries == ["leave law 2026"]


def test_default_pipeline_kb_only_path_is_unchanged():
    p = default_pipeline()
    kb_ctx = make_ctx()
    kb_ctx.web_search = False
    active = [s.stage for s in p.steps if s.when is None or s.when(kb_ctx)]
    assert [s.name for s in active] == ["search", "references", "fallback", "prompt", "generate"]
    assert isinstance(active[0], VectorSearch)
    web_active = [s.stage.name for s in p.steps if s.when is None or s.when(make_ctx())]
    assert web_active == ["parallel_search", "references", "fallback", "prompt", "generate"]
    for_kb = make_ctx(rewrite={"for_kb": True})
    for_kb.web_search = False
    assert [s.stage for s in p.steps if s.when is None or s.when(for_kb)][0].__class__ is Rewrite


# ---- References + citations -------------------------------------------------------------------------


async def test_references_kb_first_then_web_one_numbering():
    ctx, rec = make_ctx(), Recorder()
    ctx.hits = [kb_hit(1), kb_hit(2)]
    ctx.web_hits = [
        WebHit("Law", "https://gov.example/law", "12 days", engine="bing", score=1.23456),
        WebHit("Blog", "https://blog.example", "15 days", published_at="2026-01-01"),
    ]
    await References().run(ctx, rec)
    refs = rec.events[0][1]["references"]
    assert [(r["n"], r["source_type"]) for r in refs] == [(1, "kb"), (2, "kb"), (3, "web"), (4, "web")]
    assert refs[2] == {"n": 3, "source_type": "web", "url": "https://gov.example/law", "title": "Law", "engine": "bing", "content": "12 days", "score": 1.2346}
    assert "score" not in refs[3] and refs[3]["published_at"] == "2026-01-01"
    assert ctx.is_fallback is False

    from app.pipeline.runner import _refs_for_storage

    long = make_ctx()
    long.web_hits = [WebHit("t", "https://x.example", "y" * 5000)]
    await References().run(long, Recorder())
    assert len(_refs_for_storage(long.references)[0]["content"]) == 2000

    # CitationFilter only needs the total count: web numbers are valid, beyond them are dropped
    cf = CitationFilter(len(ctx.references))
    assert cf.filter_all("KB [1], web [4], bogus [5].") == "KB [1], web [4], bogus ."
    assert cf.cited == [1, 4]


@pytest.mark.parametrize("kb,web,fallback", [(0, 0, True), (1, 0, False), (0, 1, False)])
async def test_fallback_only_when_kb_and_web_are_both_empty(kb, web, fallback):
    ctx = make_ctx()
    ctx.hits = [kb_hit(1)] * kb
    ctx.web_hits = [WebHit("t", "https://x.example", "c")] * web
    await References().run(ctx, Recorder())
    assert ctx.is_fallback is fallback


async def test_kb_only_refs_ignore_web_hits():
    ctx = make_ctx()
    ctx.web_search = False
    ctx.hits = [kb_hit(1)]
    ctx.web_hits = [WebHit("t", "https://x.example", "c")]
    await References().run(ctx, Recorder())
    assert [r["source_type"] for r in ctx.references] == ["kb"]


# ---- API + settings --------------------------------------------------------------------------------


async def test_web_search_requested_but_not_configured_is_a_typed_error():
    llm = FakeLLM()
    providers = Providers(llm=llm, small_llm=llm, embedder=FakeEmbedder(), reranker=None)  # web_search=None
    app = create_app(Settings(_env_file=None, log_file="", database_url=TEST_DSN), providers=providers, run_worker=False)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            r = await c.post("/kb/00000000-0000-0000-0000-000000000000/chat", json={"question": "q", "web_search": True})
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["type"] == "web_search.disabled" and err["retry"] is False
    assert "WEB_SEARCH__BASE_URL" in err["hint"] and "make searxng-up" in err["hint"]


def test_web_search_disabled_error_shape():
    from app.pipeline.runner import web_search_disabled

    e = web_search_disabled()
    assert isinstance(e, AppError) and e.to_dict()["type"] == "web_search.disabled"


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("WEB_SEARCH__BASE_URL", "http://localhost:8888/")
    monkeypatch.setenv("WEB_SEARCH__MAX_RESULTS", "3")
    monkeypatch.setenv("WEB_SEARCH__BLOCKED_DOMAINS", "pinterest.com, *.quora.com")
    monkeypatch.setenv("REWRITE__FOR_KB", "true")
    monkeypatch.setenv("REWRITE__TEMPERATURE", "0.1")
    s = Settings(_env_file=None)
    assert s.web_search.base_url == "http://localhost:8888" and s.web_search.enabled
    assert s.web_search.max_results == 3 and s.web_search.blocked_domain_list == ["pinterest.com", "*.quora.com"]
    assert s.rewrite.for_kb is True and s.rewrite.temperature == 0.1 and s.rewrite.enabled is True
    p = Providers.from_settings(s)
    assert p.web_search is not None and p.web_search.name == "searxng"
    assert p.web_search.blocked == ("pinterest.com", "quora.com")


def test_settings_defaults_and_validation(monkeypatch):
    s = Settings(_env_file=None)
    assert s.web_search.enabled is False and s.web_search.max_results == 5 and s.web_search.timeout_s == 8
    assert (s.rewrite.enabled, s.rewrite.for_kb, s.rewrite.max_tokens, s.rewrite.temperature) == (True, False, 150, 0.3)
    assert Providers.from_settings(s).web_search is None
    monkeypatch.setenv("WEB_SEARCH__BASE_URL", "localhost:8888")
    with pytest.raises(ValueError, match="absolute http"):
        Settings(_env_file=None)
