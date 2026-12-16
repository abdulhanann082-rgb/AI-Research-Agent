"""Fetch a web page and return clean readable text."""
import logging
from concurrent.futures import ThreadPoolExecutor

import httpx
from bs4 import BeautifulSoup

log = logging.getLogger(__name__)
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; AIResearchAgent/1.0)"}


def fetch_page_text(url: str, max_chars: int = 12000) -> str:
    """Return visible page text, or '' on any failure (never raises)."""
    try:
        resp = httpx.get(url, headers=HEADERS, timeout=15, follow_redirects=True)
        resp.raise_for_status()
        if "html" not in resp.headers.get("content-type", ""):
            return ""
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
            tag.decompose()
        text = " ".join(soup.get_text(" ", strip=True).split())
        return text[:max_chars]
    except Exception as exc:
        log.info("Could not fetch %s: %s", url, exc)
        return ""


def fetch_many(urls: list[str]) -> dict[str, str]:
    with ThreadPoolExecutor(max_workers=6) as pool:
        return dict(zip(urls, pool.map(fetch_page_text, urls)))
