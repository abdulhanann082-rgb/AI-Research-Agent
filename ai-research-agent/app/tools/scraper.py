
"""Fetch a web page and return clean readable text (SSRF-safe)."""

import logging
from concurrent.futures import ThreadPoolExecutor

from bs4 import BeautifulSoup

from app.tools.safe_http import UnsafeURLError, safe_get

log = logging.getLogger(__name__)


def fetch_page_text(url: str, max_chars: int = 12000) -> str:
    """Return visible page text, or '' on any failure (never raises)."""
    try:
        _, content_type, body = safe_get(url, timeout=15)

        if "html" not in content_type.lower():
            return ""

        soup = BeautifulSoup(body, "html.parser")

        for tag in soup(
            ["script", "style", "nav", "footer", "header", "aside", "form"]
        ):
            tag.decompose()

        text = " ".join(soup.get_text(" ", strip=True).split())
        return text[:max_chars]

    except UnsafeURLError as exc:
        log.warning("Blocked unsafe URL %s: %s", url, exc)
        return ""

    except Exception as exc:  # noqa: BLE001
        # Fetching one page must not stop the research workflow.
        log.info("Could not fetch %s: %s", url, exc)
        return ""


def fetch_many(urls: list[str]) -> dict[str, str]:
    with ThreadPoolExecutor(max_workers=6) as pool:
        return dict(zip(urls, pool.map(fetch_page_text, urls)))
