"""Provider "doctor": is each configured provider reachable, and does the embedding dimension
match what is already indexed? Port of WeKnora `handler/initialization.go:1974-2071`, with
the error → hint mapping kept but returned as structured data.

CLI: `python -m app.providers.doctor` (same checks, printed as JSON).
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from app.providers.base import LLM, ChatMessage, Embedder, GenOptions, ProviderError, Reranker, WebSearch

HINTS: dict[str, str] = {
    "auth": "Authentication failed — check the API key.",
    "forbidden": "The API key lacks permission for this model/endpoint.",
    "not_found": "Endpoint or model not found — check the base URL (does it need a /v1 suffix?) and the model name (for Ollama: `ollama pull <model>`).",
    "timeout": "Timed out — check the network, or that the model is loaded (the first call to a local model can be slow).",
    "unreachable": "Cannot connect — check the base URL and that the server is running (Ollama: `ollama serve`).",
    "rate_limited": "Rate limited — wait and retry, or raise the provider quota.",
    "server": "The provider returned a server error — retry later.",
    "bad_response": "The provider answered in an unexpected format — is this really an OpenAI-compatible endpoint?",
    "other": "Request failed — see `error` for the provider's message.",
}


# SearXNG-specific wording for the same error kinds.
WEB_HINTS: dict[str, str] = {
    **HINTS,
    "forbidden": "SearXNG refused format=json — add `json` to `search.formats` in its settings.yml (see docker/searxng/settings.yml) and restart it.",
    "rate_limited": "SearXNG's bot limiter blocked the request — set `server.limiter: false` in its settings.yml.",
    "not_found": "No /search endpoint at WEB_SEARCH__BASE_URL — check the URL (e.g. http://localhost:8888).",
    "unreachable": "Cannot connect to SearXNG — start it with `make searxng-up` and check WEB_SEARCH__BASE_URL.",
    "timeout": "SearXNG timed out — its upstream engines may be slow or blocked; retry, or raise WEB_SEARCH__TIMEOUT_S.",
    "bad_response": "SearXNG did not return JSON — enable `json` in `search.formats` of its settings.yml.",
}


def _fail(e: Exception, hints: dict[str, str] = HINTS) -> dict[str, Any]:
    if isinstance(e, ProviderError):
        return {"available": False, "error_kind": e.kind, "error": e.message[:500], "hint": hints[e.kind]}
    return {"available": False, "error_kind": "other", "error": repr(e)[:500], "hint": hints["other"]}


async def check_llm(llm: LLM) -> dict[str, Any]:
    base = {"provider": llm.name, "model": llm.model}
    t0 = time.perf_counter()
    try:
        out = await llm.complete(
            [ChatMessage("user", "Reply with the single word: pong")], GenOptions(max_tokens=16)
        )
    except Exception as e:  # noqa: BLE001
        return base | _fail(e)
    return base | {
        "available": True,
        "latency_ms": round((time.perf_counter() - t0) * 1000),
        "sample": out.text.strip()[:40],
        "finish_reason": out.finish_reason,
    }


async def check_embedder(embedder: Embedder, indexed_dims: list[int] | None = None) -> dict[str, Any]:
    base = {"provider": embedder.name, "model": embedder.model}
    t0 = time.perf_counter()
    try:
        vecs = await embedder.embed(["hello"], kind="query")
    except Exception as e:  # noqa: BLE001
        return base | _fail(e)
    dim = len(vecs[0])
    res: dict[str, Any] = base | {
        "available": True,
        "dimension": dim,
        "latency_ms": round((time.perf_counter() - t0) * 1000),
    }
    if indexed_dims is not None:
        res["indexed_dimensions"] = indexed_dims
        # Harness rule 4: a query vector must match the index dimension.
        res["dimension_matches_index"] = not indexed_dims or dim in indexed_dims
        if not res["dimension_matches_index"]:
            res["hint"] = (
                f"Model returns {dim}-d vectors but the index holds {indexed_dims}. "
                "Changing the embedding model requires re-indexing the knowledge bases."
            )
    return res


async def check_reranker(reranker: Reranker | None) -> dict[str, Any]:
    if reranker is None:
        return {"configured": False, "available": False, "hint": "Set RERANK__BASE_URL to enable reranking."}
    base = {"configured": True, "provider": reranker.name, "model": reranker.model}
    t0 = time.perf_counter()
    try:
        res = await reranker.rerank("capital of France", ["Paris is the capital of France.", "Bananas are yellow."])
    except Exception as e:  # noqa: BLE001
        return base | _fail(e)
    return base | {
        "available": True,
        "latency_ms": round((time.perf_counter() - t0) * 1000),
        "ranking_ok": bool(res) and res[0].index == 0,
        "scores": [round(r.score, 4) for r in res],
    }


def _format_unresponsive(engines: list[Any]) -> str:
    parts = []
    for e in engines[:10]:
        if isinstance(e, (list, tuple)) and e:
            parts.append(f"{e[0]} ({e[1]})" if len(e) > 1 and e[1] else str(e[0]))
        else:
            parts.append(str(e))
    return ", ".join(parts)


async def check_web_search(web: WebSearch | None, query: str = "wikipedia") -> dict[str, Any]:
    if web is None:
        return {
            "configured": False,
            "available": False,
            "hint": "Web search is off. Set WEB_SEARCH__BASE_URL=http://localhost:8888 and run `make searxng-up` to enable it.",
        }
    base = {"configured": True, "provider": web.name}
    t0 = time.perf_counter()
    unresponsive: list[Any] = []
    try:
        detailed = getattr(web, "search_detailed", None)
        if detailed is not None:
            hits, unresponsive = await detailed(query, 5)
        else:
            hits = await web.search(query, 5)
    except Exception as e:  # noqa: BLE001
        return base | _fail(e, WEB_HINTS)
    res: dict[str, Any] = base | {
        "available": True,
        "latency_ms": round((time.perf_counter() - t0) * 1000),
        "result_count": len(hits),
    }
    if unresponsive:
        res["unresponsive_engines"] = unresponsive[:10]
    if not hits:
        detail = _format_unresponsive(unresponsive)
        res["hint"] = (
            f"SearXNG answered but returned no results; unresponsive engines: {detail}. "
            "Check that the SearXNG container can reach the internet, or enable other engines."
            if detail
            else "SearXNG answered but returned no results — check its enabled engines and that it can reach the internet."
        )
    return res


async def run_doctor(providers: Any, indexed_dims: list[int] | None = None) -> dict[str, Any]:
    checks = [
        check_llm(providers.llm), check_embedder(providers.embedder, indexed_dims), check_reranker(providers.reranker),
        check_web_search(getattr(providers, "web_search", None)),
    ]  # fmt: skip
    same_small = providers.small_llm is providers.llm
    if not same_small:
        checks.append(check_llm(providers.small_llm))
    results = await asyncio.gather(*checks)
    report: dict[str, Any] = {"llm": results[0], "embedding": results[1], "rerank": results[2], "web_search": results[3]}
    report["small_llm"] = {"same_as_llm": True} if same_small else results[4]
    required = [report["llm"], report["embedding"]] + ([] if same_small else [report["small_llm"]])
    report["healthy"] = all(r.get("available") for r in required) and report["embedding"].get(
        "dimension_matches_index", True
    )
    return report


async def _main() -> None:
    from app.config import get_settings
    from app.providers.factory import Providers

    s = get_settings()
    providers = Providers.from_settings(s)
    dims: list[int] | None = None
    try:
        from app.store import db

        await db.connect(s.database_url)
        dims = await db.indexed_dimensions()
    except Exception as e:  # noqa: BLE001
        print(f"(database unavailable, skipping index-dimension check: {e!r})")
    try:
        print(json.dumps(await run_doctor(providers, dims), indent=2, ensure_ascii=False))
    finally:
        await providers.aclose()
        from app.store import db

        await db.close()


if __name__ == "__main__":
    asyncio.run(_main())
