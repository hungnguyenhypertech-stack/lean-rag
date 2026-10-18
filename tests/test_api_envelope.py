from __future__ import annotations

import httpx
import pytest
from fastapi import APIRouter

from app.api.errors import AppError, ConfirmationRequired
from app.config import Settings
from app.main import create_app
from app.providers.base import ProviderError
from app.providers.factory import Providers
from tests.conftest import TEST_DSN, FakeEmbedder, FakeLLM


def make_app(llm=None, embedder=None):
    providers = Providers(llm=llm or FakeLLM(), small_llm=llm or FakeLLM(), embedder=embedder or FakeEmbedder(dim=8), reranker=None)
    app = create_app(Settings(database_url=TEST_DSN, _env_file=None, log_file=""), providers=providers, run_worker=False)
    router = APIRouter()

    @router.get("/boom")
    async def boom():
        raise AppError("kb missing", type="kb.not_found", status_code=404, hint="List KBs with GET /kb.")

    @router.delete("/confirm")
    async def confirm():
        raise ConfirmationRequired("the knowledge base")

    @router.get("/crash")
    async def crash():
        raise RuntimeError("secret internals")

    @router.get("/typed")
    async def typed(n: int):
        return {"n": n}

    app.include_router(router)
    return app


@pytest.fixture
async def client():
    app = make_app()
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            yield c


async def test_app_error_envelope(client):
    r = await client.get("/boom")
    assert r.status_code == 404
    body = r.json()
    assert body["ok"] is False
    assert body["error"] == {"type": "kb.not_found", "message": "kb missing", "hint": "List KBs with GET /kb.", "retry": False}
    assert body["meta"]["request_id"] == r.headers["x-request-id"]


async def test_confirmation_required(client):
    r = await client.delete("/confirm")
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "request.confirmation_required"
    assert "confirm=true" in r.json()["error"]["hint"]


async def test_unknown_route_and_validation(client):
    r = await client.get("/nope")
    assert r.status_code == 404 and r.json()["error"]["type"] == "route.not_found"
    r = await client.get("/typed", params={"n": "x"})
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["type"] == "request.validation" and err["details"]["fields"][0]["loc"] == "query.n"


async def test_unhandled_error_hides_internals(client):
    r = await client.get("/crash")
    assert r.status_code == 500
    assert "secret" not in r.text
    assert r.json()["error"]["type"] == "internal.error"


async def test_request_id_is_propagated(client):
    r = await client.get("/health", headers={"X-Request-ID": "abc123"})
    assert r.headers["x-request-id"] == "abc123"
    assert r.json()["meta"]["request_id"] == "abc123"


async def test_health_answers_even_without_db(client):
    r = await client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["data"]["status"] in {"ok", "degraded"}


async def test_health_providers_reports_hints():
    app = make_app(llm=FakeLLM(fail=ProviderError("x", "unreachable", "refused")))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            r = await c.get("/health/providers")
    data = r.json()["data"]
    assert data["healthy"] is False
    assert data["llm"]["available"] is False
    assert "ollama serve" in data["llm"]["hint"]
    assert data["embedding"]["dimension"] == 8


async def test_debug_logs_endpoint_filters_by_request_id(client):
    await client.get("/boom", headers={"X-Request-ID": "dbg-1"})
    import logging

    from app.obs import request_id_var

    token = request_id_var.set("dbg-1")
    logging.getLogger("app.test").warning("something odd", extra={"fields": {"k": 1}})
    request_id_var.reset(token)
    r = await client.get("/debug/logs", params={"request_id": "dbg-1"})
    body = r.json()
    assert body["ok"] and body["meta"]["last_seq"] >= 1
    assert any(rec["msg"] == "something odd" and rec["k"] == 1 for rec in body["data"])
    assert all(rec.get("request_id") == "dbg-1" for rec in body["data"])
    after = body["meta"]["last_seq"]
    assert (await client.get("/debug/logs", params={"after": after, "request_id": "dbg-1"})).json()["data"] == []


async def test_debug_logs_can_be_disabled():
    providers = Providers(llm=FakeLLM(), small_llm=FakeLLM(), embedder=FakeEmbedder(dim=8), reranker=None)
    app = create_app(Settings(database_url=TEST_DSN, _env_file=None, log_file="", debug_endpoints=False), providers=providers, run_worker=False)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            r = await c.get("/debug/logs")
    assert r.status_code == 404 and r.json()["error"]["type"] == "route.not_found"
