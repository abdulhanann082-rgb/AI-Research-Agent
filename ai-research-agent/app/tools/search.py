
"""Web search tool. Uses Tavily when a key is set, otherwise DuckDuckGo."""

import logging

import httpx

from app.config import settings

log = logging.getLogger(__name__)


def _tavily(query: str, n: int) -> list[dict]:
    resp = httpx.post(
        "https://api.tavily.com/search",
        json={
            "api_key": settings.tavily_api_key,
            "query": query,
            "max_results": n,
        },
        timeout=30,
    )
    resp.raise_for_status()

    return [
        {
            "title": result.get("title", ""),
            "url": result["url"],
            "snippet": result.get("content", ""),
        }
        for result in resp.json().get("results", [])
        if result.get("url")
    ]


_BACKENDS = ["auto", "bing", "duckduckgo"]


def _duckduckgo(query: str, n: int) -> list[dict]:
    try:
        from ddgs import DDGS
    except ImportError:  # older package name
        from duckduckgo_search import DDGS

    last_exc: Exception | None = None

    for backend in _BACKENDS:
        try:
            results = DDGS(timeout=15).text(
                query,
                max_results=n,
                backend=backend,
            )
        except Exception as exc:  # noqa: BLE001
            # Try the next search backend if this one fails.
            log.warning("Search backend '%s' failed: %s", backend, exc)
            last_exc = exc
            continue

        if results:
            return [
                {
                    "title": result.get("title", ""),
                    "url": result["href"],
                    "snippet": result.get("body", ""),
                }
                for result in results
                if result.get("href")
            ]

    if last_exc:
        raise last_exc

    return []


def web_search(
    query: str,
    max_results: int | None = None,
) -> list[dict]:
    """Return a list of {title, url, snippet}. Raises on total failure."""
    n = max_results or settings.results_per_query

    if settings.tavily_api_key:
        try:
            return _tavily(query, n)
        except Exception as exc:  # noqa: BLE001
            # Fall back to DuckDuckGo if Tavily fails.
            log.warning(
                "Tavily failed (%s); falling back to DuckDuckGo",
                exc,
            )

    return _duckduckgo(query, n)




