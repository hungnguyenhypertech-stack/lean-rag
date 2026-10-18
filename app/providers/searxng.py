"""Web search through a self-hosted SearXNG instance (`GET {base}/search?q=&format=json&language=all`).

Self-hosted only: questions never go to a third-party search API. The instance must allow the JSON
format (`search.formats: [html, json]` in its settings.yml, see `docker/searxng/settings.yml`), or it
answers 403.

Filtering applied to results: http(s) URLs only, canonical-URL dedupe (lower-case scheme/host, no
fragment, no trailing slash), domain blocklist (a blocked domain also blocks its subdomains), and a cap
of `max_results`. `safesearch` is not sent, so the instance's own setting applies.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from app.providers.base import ProviderError, WebHit
from app.providers.openai_compat import map_http_error


def validate_base_url(url: str) -> str:
    """An absolute http(s) URL without query or fragment. Returns it without a trailing slash."""
    base = url.strip()
    parts = urlsplit(base)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"web search base URL must be an absolute http(s) URL, got {url!r}")
    if parts.query or parts.fragment:
        raise ValueError(f"web search base URL must not contain a query or fragment, got {url!r}")
    return base.rstrip("/")


def canonical_url(url: str) -> str | None:
    """Key used for dedupe; None when the URL is not http(s)."""
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        return None
    path = parts.path.rstrip("/")
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, parts.query, ""))


def normalize_domains(domains: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    out = []
    for d in domains:
        d = d.strip().lower().removeprefix("*.").strip(".")
        if d:
            out.append(d)
    return tuple(dict.fromkeys(out))


def is_blocked(host: str, blocked: tuple[str, ...]) -> bool:
    host = host.lower().rstrip(".")
    return any(host == d or host.endswith("." + d) for d in blocked)


def _engine(r: dict[str, Any]) -> str:
    engine = r.get("engine")
    if isinstance(engine, str) and engine:
        return engine
    engines = r.get("engines")
    if isinstance(engines, list) and engines and isinstance(engines[0], str):
        return engines[0]
    return ""


def _score(r: dict[str, Any]) -> float | None:
    s = r.get("score")
    return float(s) if isinstance(s, (int, float)) and not isinstance(s, bool) else None


def filter_results(results: list[Any], max_results: int, blocked: tuple[str, ...]) -> list[WebHit]:
    hits: list[WebHit] = []
    seen: set[str] = set()
    for r in results:
        if len(hits) >= max_results:
            break
        if not isinstance(r, dict) or not isinstance(r.get("url"), str):
            continue
        key = canonical_url(r["url"])
        if key is None or key in seen:
            continue
        host = urlsplit(key).hostname or ""
        if is_blocked(host, blocked):
            continue
        title = r.get("title") if isinstance(r.get("title"), str) else ""
        content = r.get("content") if isinstance(r.get("content"), str) else ""
        if not title.strip() and not content.strip():
            continue
        seen.add(key)
        published = r.get("publishedDate")
        hits.append(
            WebHit(
                title=title.strip() or host,
                url=r["url"].strip(),
                content=content.strip(),
                engine=_engine(r),
                published_at=published if isinstance(published, str) and published else None,
                score=_score(r),
            )
        )
    return hits


class SearxngWebSearch:
    name = "searxng"

    def __init__(
        self,
        base_url: str,
        timeout_s: float = 8.0,
        blocked_domains: list[str] | tuple[str, ...] = (),
        client: httpx.AsyncClient | None = None,
    ):
        self.base_url = validate_base_url(base_url)
        self.blocked = normalize_domains(blocked_domains)
        self._client = client or httpx.AsyncClient(
            base_url=self.base_url,
            headers={"Accept": "application/json", "User-Agent": "lean-rag/0.1"},
            timeout=httpx.Timeout(timeout_s, connect=min(timeout_s, 5.0)),
        )

    async def search_detailed(self, query: str, max_results: int = 5) -> tuple[list[WebHit], list[Any]]:
        """Hits plus SearXNG's `unresponsive_engines` (`[[engine, reason], …]`), for the doctor."""
        q = query.strip()
        if not q or max_results <= 0:
            return [], []
        try:
            resp = await self._client.get("/search", params={"q": q, "format": "json", "language": "all"})
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, dict):
                raise TypeError(f"expected a JSON object, got {type(data).__name__}")
            results = data.get("results") or []
            if not isinstance(results, list):
                raise TypeError("`results` is not a list")
        except Exception as e:  # noqa: BLE001 — normalized below
            err = map_http_error(self.name, e)
            if err.kind == "bad_response":
                err = ProviderError(
                    self.name, "bad_response", f"{err.message} (is `json` in search.formats of settings.yml?)"
                )
            raise err from e
        unresponsive = data.get("unresponsive_engines") or []
        return filter_results(results, max_results, self.blocked), unresponsive if isinstance(unresponsive, list) else []

    async def search(self, query: str, max_results: int = 5) -> list[WebHit]:
        hits, _ = await self.search_detailed(query, max_results)
        return hits

    async def aclose(self) -> None:
        await self._client.aclose()
