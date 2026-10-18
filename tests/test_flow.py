"""End-to-end through the real app + Postgres (skipped when Postgres is down):
upload → worker → search → chat events → persistence, plus stop, resume, fallback, limits, leakage."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

import httpx
import pytest

from app.config import Settings
from app.main import create_app
from app.providers.factory import Providers
from tests.conftest import TEST_DSN, FakeEmbedder, FakeLLM, FakeWebSearch

LEAVE = (
    "Annual leave policy. Employees get 12 days of paid annual leave per year. "
    "Unused annual leave can be carried over until March.\n\n"
    "Nhân viên được hưởng 12 ngày nghỉ phép có lương mỗi năm."
)
EXPENSE = "Expense policy. Travel expenses must be submitted within 30 days with receipts. Policy code FIN-007."


def parse_sse(text: str) -> list[dict]:
    events = []
    for block in text.split("\n\n"):
        ev: dict = {}
        for line in block.splitlines():
            if line.startswith("id: "):
                ev["id"] = int(line[4:])
            elif line.startswith("event: "):
                ev["type"] = line[7:]
            elif line.startswith("data: "):
                ev["data"] = json.loads(line[6:])
        if "type" in ev:
            events.append(ev)
    return events


@pytest.fixture
async def app_client(pg, tmp_path) -> AsyncIterator[tuple]:
    settings = Settings(
        _env_file=None, log_file="", database_url=TEST_DSN, upload_dir=str(tmp_path / "uploads"), max_upload_mb=1,
        chunk_size=120, chunk_overlap=20, retrieval_top_k=3, chunk_strategy="fixed", chunk_parent_child=False,
        chunk_context_header=False,  # Phase 1 flow: fixed-size chunks
    )  # fmt: skip
    llm = FakeLLM(text="Employees get 12 days [1] of leave [9].")
    providers = Providers(llm=llm, small_llm=llm, embedder=FakeEmbedder(dim=64), reranker=None)
    app = create_app(settings, providers=providers, run_worker=True)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t", timeout=20) as c:
            yield app, c


async def make_kb(c: httpx.AsyncClient, name: str) -> str:
    r = await c.post("/kb", json={"name": name})
    assert r.status_code == 201, r.text
    return r.json()["data"]["id"]


async def upload(c: httpx.AsyncClient, kb: str, name: str, text: str) -> dict:
    r = await c.post(f"/kb/{kb}/documents", files={"file": (name, text.encode(), "text/plain")})
    assert r.status_code == 202, r.text
    return r.json()


async def wait_ready(c: httpx.AsyncClient, kb: str, doc_id: str, timeout: float = 10) -> dict:
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        r = await c.get(f"/kb/{kb}/documents/status", params={"ids": doc_id})
        st = r.json()["data"][0]
        if st["status"] in ("ready", "failed"):
            return st
        assert asyncio.get_running_loop().time() < deadline, st
        await asyncio.sleep(0.05)


async def ask(
    c: httpx.AsyncClient, kb: str, question: str, session_id: str | None = None, web_search: bool | None = None
) -> tuple[dict, list[dict]]:
    body: dict = {"question": question, "session_id": session_id}
    if web_search is not None:
        body["web_search"] = web_search
    r = await c.post(f"/kb/{kb}/chat", json=body)
    assert r.status_code == 202, r.text
    data = r.json()["data"]
    ev = await c.get(data["events_url"])
    assert ev.headers["content-type"].startswith("text/event-stream")
    assert ev.headers["x-accel-buffering"] == "no"
    return data, parse_sse(ev.text)


async def test_ingest_search_chat_end_to_end(app_client):
    app, c = app_client
    kb_a, kb_b = await make_kb(c, "HR"), await make_kb(c, "Finance")
    doc = (await upload(c, kb_a, "leave.txt", LEAVE))["data"]
    await upload(c, kb_b, "expense.txt", EXPENSE)
    st = await wait_ready(c, kb_a, doc["id"])
    assert st["status"] == "ready" and st["chunk_count"] >= 2

    # duplicate upload is detected by hash
    dup = await upload(c, kb_a, "leave-copy.txt", LEAVE)
    assert dup["meta"]["duplicate"] is True and dup["data"]["id"] == doc["id"]

    # raw search stays inside the KB (no cross-KB leakage)
    r = await c.post(f"/kb/{kb_a}/search", json={"query": "how many days of annual leave", "top_k": 3})
    hits = r.json()["data"]
    assert hits and all(h["filename"] == "leave.txt" for h in hits)
    assert "annual leave" in hits[0]["content"].lower()
    docs_b = (await c.get(f"/kb/{kb_b}/documents")).json()["data"]
    await wait_ready(c, kb_b, docs_b[0]["id"])
    r = await c.post(f"/kb/{kb_b}/search", json={"query": "annual leave days", "top_k": 5})
    assert {h["filename"] for h in r.json()["data"]} == {"expense.txt"}

    # chat: event order, citation filtering, persistence
    data, events = await ask(c, kb_a, "How many days of annual leave do I get?")
    types = [e["type"] for e in events]
    assert types[0] == "init" and types[-1] == "complete"
    assert types.index("references") < types.index("answer")
    assert [e["id"] for e in events] == list(range(1, len(events) + 1))
    status = [e["data"] for e in events if e["type"] == "status"]
    assert status[0] == {"stage": "searching", "state": "running"} and status[1]["count"] >= 1
    complete = events[-1]["data"]
    assert complete["final_content"] == "Employees get 12 days [1] of leave ."  # [9] dropped: only 3 sources
    assert complete["cited"] == [1] and complete["status"] == "done" and complete["is_fallback"] is False
    streamed = "".join(e["data"]["delta"] for e in events if e["type"] == "answer")
    assert streamed.strip() == complete["final_content"]
    msg = (await c.get(f"/messages/{data['message_id']}")).json()["data"]
    assert msg["status"] == "done" and msg["content"] == complete["final_content"] and msg["cited"] == [1]
    assert len(msg["refs"]) >= 1 and msg["timeline"][0]["stage"] == "searching"

    # the prompt got the sources and answer language; the system prompt stayed static
    sent = app.state.providers.llm.calls[-1]
    assert sent[0].role == "system" and "<source id=" not in sent[0].content
    assert "Annual leave policy" in sent[-1].content and "Answer in English." in sent[-1].content

    # resume from an offset: only later events
    ev = await c.get(f"/messages/{data['message_id']}/events", params={"from": 3})
    assert [e["id"] for e in parse_sse(ev.text)] == [e["id"] for e in events if e["id"] > 3]
    ev = await c.get(f"/messages/{data['message_id']}/events", headers={"Last-Event-ID": str(len(events))})
    assert parse_sse(ev.text) == []

    # second turn in the same session carries history
    _, events2 = await ask(c, kb_a, "And can I carry it over?", session_id=data["session_id"])
    sent = app.state.providers.llm.calls[-1]
    assert [m.role for m in sent] == ["system", "user", "assistant", "user"]
    assert sent[1].content == "How many days of annual leave do I get?"
    msgs = (await c.get(f"/sessions/{data['session_id']}/messages")).json()["data"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
    sessions = (await c.get(f"/kb/{kb_a}/sessions")).json()["data"]
    s = next(s for s in sessions if s["id"] == data["session_id"])
    assert s["preview"] == "How many days of annual leave do I get?" and s["turn_count"] == 2


async def test_replay_after_log_is_gone(app_client):
    app, c = app_client
    kb = await make_kb(c, "HR")
    doc = (await upload(c, kb, "leave.txt", LEAVE))["data"]
    await wait_ready(c, kb, doc["id"])
    data, events = await ask(c, kb, "annual leave?")
    app.state.hub._logs.clear()  # simulate GC / restart
    replay = parse_sse((await c.get(data["events_url"])).text)
    assert [e["type"] for e in replay] == ["init", "references", "answer", "complete"]
    assert replay[-1]["data"]["final_content"] == events[-1]["data"]["final_content"]


async def test_fallback_on_empty_kb_never_calls_llm(app_client):
    app, c = app_client
    kb = await make_kb(c, "Empty")
    n_calls = len(app.state.providers.llm.calls)
    _, events = await ask(c, kb, "Nghỉ phép bao nhiêu ngày?")
    complete = events[-1]["data"]
    assert complete["is_fallback"] is True and complete["status"] == "done"
    assert "chưa có tài liệu" in complete["final_content"]  # Vietnamese question → Vietnamese decline
    assert len(app.state.providers.llm.calls) == n_calls


async def test_stop_keeps_partial_text(app_client):
    app, c = app_client
    kb = await make_kb(c, "HR")
    doc = (await upload(c, kb, "leave.txt", LEAVE))["data"]
    await wait_ready(c, kb, doc["id"])
    slow = FakeLLM(text="w0 [1] " + " ".join(f"w{i}" for i in range(1, 200)), delay=0.01)
    app.state.providers.llm = slow
    r = await c.post(f"/kb/{kb}/chat", json={"question": "annual leave?"})
    mid = r.json()["data"]["message_id"]
    log = app.state.hub.get(mid)
    while sum(1 for e in log.events if e.type == "answer") < 5:
        await asyncio.sleep(0.01)
    r = await c.post(f"/messages/{mid}/stop")
    assert r.json()["data"]["status"] == "stopped"
    events = parse_sse((await c.get(f"/messages/{mid}/events")).text)
    complete = events[-1]
    assert complete["type"] == "complete" and complete["data"]["status"] == "stopped"
    assert complete["data"]["is_fallback"] is False
    msg = (await c.get(f"/messages/{mid}")).json()["data"]
    assert msg["status"] == "stopped" and msg["content"].startswith("w0 [1] w1") and "w199" not in msg["content"]
    assert msg["cited"] == [1]  # citations seen before the stop are kept
    # stopping again is harmless
    assert (await c.post(f"/messages/{mid}/stop")).json()["data"]["status"] == "stopped"


async def test_truncated_and_duplicate_done(app_client):
    app, c = app_client
    kb = await make_kb(c, "HR")
    doc = (await upload(c, kb, "leave.txt", LEAVE))["data"]
    await wait_ready(c, kb, doc["id"])
    app.state.providers.llm = FakeLLM(text="Cut off", finish_reason="length", done_twice=True)
    _, events = await ask(c, kb, "annual leave?")
    complete = events[-1]["data"]
    assert complete["truncated"] is True and complete["usage"]["input_tokens"] == 10


async def test_llm_failure_becomes_error_event(app_client):
    from app.providers.base import ProviderError

    app, c = app_client
    kb = await make_kb(c, "HR")
    doc = (await upload(c, kb, "leave.txt", LEAVE))["data"]
    await wait_ready(c, kb, doc["id"])
    app.state.providers.llm = FakeLLM(fail=ProviderError("x", "unreachable", "refused"))
    data, events = await ask(c, kb, "annual leave?")
    assert events[-1]["type"] == "error" and events[-1]["data"]["type"] == "provider.llm_unavailable"
    assert "health/providers" in events[-1]["data"]["hint"]
    assert (await c.get(f"/messages/{data['message_id']}")).json()["data"]["status"] == "failed"


async def test_upload_limits_and_types(app_client):
    _, c = app_client
    kb = await make_kb(c, "HR")
    r = await c.post(f"/kb/{kb}/documents", files={"file": ("big.txt", b"x" * (2 * 1024 * 1024), "text/plain")})
    assert r.status_code == 413 and r.json()["error"]["type"] == "upload.too_large"
    r = await c.post(f"/kb/{kb}/documents", files={"file": ("x.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 415 and r.json()["error"]["type"] == "upload.unsupported_type"
    r = await c.post(f"/kb/{kb}/documents", files={"file": ("e.txt", b"", "text/plain")})
    assert r.json()["error"]["type"] == "upload.empty"


async def test_failed_parse_is_reported(app_client):
    _, c = app_client
    kb = await make_kb(c, "HR")
    doc = (await upload(c, kb, "blank.txt", "   \n\x00  "))["data"]
    st = await wait_ready(c, kb, doc["id"])
    assert st["status"] == "failed" and st["error_code"] == "EMPTY_TEXT"


async def test_delete_requires_confirmation(app_client):
    _, c = app_client
    kb = await make_kb(c, "HR")
    doc = (await upload(c, kb, "leave.txt", LEAVE))["data"]
    await wait_ready(c, kb, doc["id"])
    r = await c.delete(f"/kb/{kb}/documents/{doc['id']}")
    assert r.status_code == 400 and r.json()["error"]["type"] == "request.confirmation_required"
    r = await c.delete(f"/kb/{kb}/documents/{doc['id']}", params={"confirm": "true"})
    assert r.json()["ok"] is True
    r = await c.post(f"/kb/{kb}/search", json={"query": "annual leave"})
    assert r.json()["data"] == []
    assert (await c.delete(f"/kb/{kb}", params={"confirm": "true"})).json()["ok"] is True
    assert (await c.get(f"/kb/{kb}")).json()["error"]["type"] == "kb.not_found"


async def test_embedding_dimension_mismatch_is_explained(app_client):
    app, c = app_client
    kb = await make_kb(c, "HR")
    doc = (await upload(c, kb, "leave.txt", LEAVE))["data"]
    await wait_ready(c, kb, doc["id"])
    app.state.providers.embedder = FakeEmbedder(dim=32)
    r = await c.post(f"/kb/{kb}/search", json={"query": "annual leave"})
    assert r.status_code == 409 and r.json()["error"]["type"] == "embedding.dimension_mismatch"


async def test_bad_ids_are_typed_errors(app_client):
    _, c = app_client
    assert (await c.get("/kb/not-a-uuid")).json()["error"]["type"] == "kb.invalid_id"
    assert (await c.get("/messages/00000000-0000-0000-0000-000000000000/events")).json()["error"]["type"] == "message.not_found"


async def test_kb_only_turn_is_unchanged_by_web_search_feature(app_client):
    app, c = app_client
    app.state.providers.web_search = FakeWebSearch()  # configured, but not requested
    kb = await make_kb(c, "HR")
    doc = (await upload(c, kb, "leave.txt", LEAVE))["data"]
    await wait_ready(c, kb, doc["id"])
    _, events = await ask(c, kb, "annual leave?", web_search=False)
    assert app.state.providers.web_search.queries == []
    assert all(e["data"]["stage"] == "searching" for e in events if e["type"] == "status" and e["data"]["stage"] != "generating")
    refs = next(e["data"]["references"] for e in events if e["type"] == "references")
    assert refs and all(r["source_type"] == "kb" for r in refs)
    sent = app.state.providers.llm.calls[-1]
    from app.pipeline.stages.prompt import system_prompt

    assert sent[0].content == system_prompt() and "<web_sources>" not in sent[-1].content
    assert events[-1]["data"]["degraded"] == []


async def test_web_search_turn_end_to_end(app_client):
    app, c = app_client
    kb = await make_kb(c, "HR")
    doc = (await upload(c, kb, "leave.txt", LEAVE))["data"]
    await wait_ready(c, kb, doc["id"])
    app.state.settings.retrieval_top_k = 1
    web = FakeWebSearch()
    app.state.providers.web_search = web
    app.state.providers.small_llm = FakeLLM(text='```json\n{"query": "annual leave law 2026"}\n```')
    app.state.providers.llm = FakeLLM(text="Policy: 12 days [1]. The law agrees [2]; a blog says 15 [3] [7].")

    data, events = await ask(c, kb, "How many days of annual leave, and what does the law say?", web_search=True)
    types = [e["type"] for e in events]
    assert types[0] == "init" and types[-1] == "complete"
    status = [(e["data"]["stage"], e["data"]["state"]) for e in events if e["type"] == "status"]
    assert {("searching", "running"), ("searching", "done"), ("web_searching", "running"), ("web_searching", "done")} <= set(status)
    ref_i = types.index("references")
    last_search = max(i for i, e in enumerate(events) if e["type"] == "status" and e["data"]["stage"] in ("searching", "web_searching"))
    assert last_search < ref_i < types.index("answer")
    assert web.queries == ["annual leave law 2026"]  # the rewrite, not the raw question

    refs = events[ref_i]["data"]["references"]
    assert [(r["n"], r["source_type"]) for r in refs] == [(1, "kb"), (2, "web"), (3, "web")]
    assert refs[1]["url"] == "https://gov.example/leave" and refs[1]["engine"] == "bing"

    complete = events[-1]["data"]
    assert complete["final_content"] == "Policy: 12 days [1]. The law agrees [2]; a blog says 15 [3] ."
    assert complete["cited"] == [1, 2, 3] and complete["is_fallback"] is False and complete["degraded"] == []

    sent = app.state.providers.llm.calls[-1]
    from app.pipeline.stages.prompt import system_prompt

    assert sent[0].content == system_prompt(web=True)
    assert '<web_source id="2" url="https://gov.example/leave" title="Leave law 2026">' in sent[-1].content

    msg = (await c.get(f"/messages/{data['message_id']}")).json()["data"]
    assert [r["source_type"] for r in msg["refs"]] == ["kb", "web", "web"] and msg["cited"] == [1, 2, 3]
    assert any(t["stage"] == "web_searching" for t in msg["timeline"])


async def test_web_search_failure_degrades_to_kb_only(app_client):
    from app.providers.base import ProviderError

    app, c = app_client
    kb = await make_kb(c, "HR")
    doc = (await upload(c, kb, "leave.txt", LEAVE))["data"]
    await wait_ready(c, kb, doc["id"])
    app.state.providers.web_search = FakeWebSearch(fail=ProviderError("searxng", "unreachable", "refused"))
    _, events = await ask(c, kb, "annual leave?", web_search=True)
    complete = events[-1]["data"]
    assert events[-1]["type"] == "complete" and complete["status"] == "done" and complete["is_fallback"] is False
    assert "web search: unreachable" in complete["degraded"]
    refs = next(e["data"]["references"] for e in events if e["type"] == "references")
    assert refs and all(r["source_type"] == "kb" for r in refs)


async def test_web_only_answer_when_kb_is_empty(app_client):
    app, c = app_client
    kb = await make_kb(c, "Empty")
    app.state.providers.web_search = FakeWebSearch()
    app.state.providers.small_llm = FakeLLM(text='{"query": "leave law"}')
    _, events = await ask(c, kb, "leave law?", web_search=True)
    complete = events[-1]["data"]
    assert complete["is_fallback"] is False  # web hits exist → answer, not the fixed decline
    refs = next(e["data"]["references"] for e in events if e["type"] == "references")
    assert [r["n"] for r in refs] == [1, 2] and all(r["source_type"] == "web" for r in refs)

    app.state.providers.web_search = FakeWebSearch(hits=[])
    n_calls = len(app.state.providers.llm.calls)
    _, events = await ask(c, kb, "leave law?", web_search=True)
    assert events[-1]["data"]["is_fallback"] is True and len(app.state.providers.llm.calls) == n_calls
