from __future__ import annotations

import httpx
import pytest

from app.providers.base import ProviderError
from app.providers.doctor import check_web_search
from app.providers.searxng import (
    SearxngWebSearch,
    canonical_url,
    is_blocked,
    normalize_domains,
    validate_base_url,
)


def adapter(handler, base: str = "http://sx:8080", **kw) -> SearxngWebSearch:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=base)
    return SearxngWebSearch(base, client=client, **kw)


def result(url: str, title: str = "T", content: str = "snippet", **extra) -> dict:
    return {"url": url, "title": title, "content": content, **extra}


async def test_ok_request_shape_and_filtering():
    seen: dict = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["path"] = req.url.path
        seen["params"] = dict(req.url.params)
        return httpx.Response(200, json={"results": [
            result("https://A.example.com/page/#frag", engine="bing", score=2.5, publishedDate="2026-01-02"),
            result("https://a.example.com/page", title="dup after canonicalization"),
            result("ftp://files.example/x"),
            result("javascript:alert(1)"),
            result("https://ads.blocked.example/x"),
            result("https://blocked.example/y"),
            result("https://notblocked.example/z", engines=["ddg", "brave"]),
            result("https://empty.example/", title="", content=""),
            {"title": "no url"},
            result("https://c.example/1"),
            result("https://d.example/2"),
        ]})  # fmt: skip

    ws = adapter(handler, blocked_domains=["Blocked.example"])
    hits = await ws.search("  annual leave  ", max_results=3)
    assert seen["path"] == "/search"
    assert seen["params"] == {"q": "annual leave", "format": "json", "language": "all"}  # no safesearch
    assert [h.url for h in hits] == ["https://A.example.com/page/#frag", "https://notblocked.example/z", "https://c.example/1"]
    assert hits[0].engine == "bing" and hits[0].score == 2.5 and hits[0].published_at == "2026-01-02"
    assert hits[1].engine == "ddg" and hits[1].score is None


async def test_base_url_with_path_is_kept():
    seen = {}

    def handler(req):
        seen["url"] = str(req.url)
        return httpx.Response(200, json={"results": []})

    await adapter(handler, base="https://tools.example/searx/").search("x")
    assert seen["url"].startswith("https://tools.example/searx/search?")


async def test_empty_results_expose_unresponsive_engines():
    def handler(req):
        return httpx.Response(200, json={"results": [], "unresponsive_engines": [["google", "timeout"], ["bing", "CAPTCHA"]]})

    ws = adapter(handler)
    hits, unresponsive = await ws.search_detailed("q")
    assert hits == [] and unresponsive == [["google", "timeout"], ["bing", "CAPTCHA"]]
    report = await check_web_search(ws)
    assert report["available"] is True and report["result_count"] == 0
    assert "google (timeout)" in report["hint"] and "bing (CAPTCHA)" in report["hint"]


async def test_empty_query_makes_no_request():
    def handler(req):
        raise AssertionError("no request expected")

    assert await adapter(handler).search("   ") == []


@pytest.mark.parametrize("status,kind", [(403, "forbidden"), (404, "not_found"), (429, "rate_limited"), (500, "server"), (502, "server")])
async def test_http_errors_are_mapped(status, kind):
    ws = adapter(lambda r: httpx.Response(status, text="nope"))
    with pytest.raises(ProviderError) as ei:
        await ws.search("q")
    assert ei.value.kind == kind and ei.value.status == status
    report = await check_web_search(ws)
    assert report["available"] is False and report["error_kind"] == kind and report["hint"]


async def test_forbidden_hint_mentions_json_format():
    report = await check_web_search(adapter(lambda r: httpx.Response(403, text="Forbidden")))
    assert "search.formats" in report["hint"]


async def test_timeout_and_unreachable():
    def timeout(req):
        raise httpx.ReadTimeout("slow", request=req)

    def refused(req):
        raise httpx.ConnectError("refused", request=req)

    with pytest.raises(ProviderError) as ei:
        await adapter(timeout).search("q")
    assert ei.value.kind == "timeout" and ei.value.retryable
    report = await check_web_search(adapter(refused))
    assert report["error_kind"] == "unreachable" and "make searxng-up" in report["hint"]


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="<html>not json</html>"),
        httpx.Response(200, json=["a", "list"]),
        httpx.Response(200, json={"results": "nope"}),
    ],
)
async def test_bad_json_is_bad_response(response):
    with pytest.raises(ProviderError) as ei:
        await adapter(lambda r: response).search("q")
    assert ei.value.kind == "bad_response" and "search.formats" in ei.value.message


async def test_doctor_when_not_configured():
    report = await check_web_search(None)
    assert report == {"configured": False, "available": False, "hint": report["hint"]}
    assert "WEB_SEARCH__BASE_URL" in report["hint"] and "make searxng-up" in report["hint"]


async def test_doctor_ok_counts_results():
    ws = adapter(lambda r: httpx.Response(200, json={"results": [result("https://a.example/")]}))
    report = await check_web_search(ws)
    assert report["available"] is True and report["result_count"] == 1 and "hint" not in report


@pytest.mark.parametrize(
    "url", ["", "localhost:8888", "ftp://x", "http://", "http://sx:8080/?q=1", "http://sx:8080/#top", "/search"]
)
def test_invalid_base_urls(url):
    with pytest.raises(ValueError):
        validate_base_url(url)


def test_valid_base_url_and_helpers():
    assert validate_base_url(" http://localhost:8888/ ") == "http://localhost:8888"
    assert canonical_url("HTTPS://Ex.COM/a/?x=1#f") == "https://ex.com/a?x=1"
    assert canonical_url("https://ex.com/") == canonical_url("https://ex.com") == "https://ex.com"
    assert canonical_url("mailto:a@b.c") is None
    blocked = normalize_domains(["*.Pinterest.com", " .x.org ", ""])
    assert blocked == ("pinterest.com", "x.org")
    assert is_blocked("www.pinterest.com", blocked) and is_blocked("x.org", blocked)
    assert not is_blocked("notpinterest.com", blocked)
