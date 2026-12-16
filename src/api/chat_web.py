"""Web search for the Chat surface (opt-in per message).

Default provider is a keyed API (Tavily or Brave Search); ``ddgs`` (scraping
public engines, no key) stays available but is unreliable. Only the short search
query leaves the server (never attachments or history). Results are snippets,
treated as untrusted reference data by the prompt. API keys are only ever sent
in request headers and never logged.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)

MAX_QUERY_CHARS = 200
MAX_SNIPPET_CHARS = 600
TAVILY_URL = "https://api.tavily.com/search"
BRAVE_URL = "https://api.search.brave.com/res/v1/web/search"
KEYED_PROVIDERS = {"tavily", "brave"}
PROVIDERS = KEYED_PROVIDERS | {"ddgs"}
_BRAVE_LOCALE = {"vn-vi": ("VN", "vi"), "jp-jp": ("JP", "ja")}
MAX_ATTEMPTS = 3
RETRY_DELAY_SECONDS = 0.6
_sleep = time.sleep
_REGIONS = {"vi": "vn-vi", "ja": "jp-jp"}


@dataclass
class WebResult:
    title: str
    url: str
    snippet: str


def region_for(language: str) -> str:
    return _REGIONS.get(language, "vn-vi")


def clean_query(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip().strip("\"'“”‘’")
    return cleaned[:MAX_QUERY_CHARS].strip()


def search_ddgs(query: str, *, max_results: int, timeout: int, region: str) -> List[WebResult]:
    """Blocking search; returns [] on any failure (callers degrade gracefully)."""
    query = clean_query(query)
    if not query:
        return []
    try:
        from ddgs import DDGS
    except ImportError:
        logger.warning("Chat web search enabled but package 'ddgs' is missing.")
        return []
    # ddgs scrapes public search engines, so single attempts fail often
    # (rate limits, empty pages, DNS hiccups). Retry, alternating the region.
    raw: list = []
    regions = [region, "wt-wt", region][:MAX_ATTEMPTS]
    for attempt, attempt_region in enumerate(regions):
        if attempt:
            _sleep(RETRY_DELAY_SECONDS)
        try:
            raw = DDGS(timeout=timeout).text(
                query, region=attempt_region, safesearch="moderate",
                max_results=max_results, backend="auto",
            ) or []
        except Exception:
            logger.info("chat web search attempt %d failed", attempt + 1, exc_info=False)
            raw = []
        if raw:
            break
    if not raw:
        logger.warning("chat web search returned nothing after %d attempts", len(regions))
        return []
    results: List[WebResult] = []
    seen = set()
    for item in raw or []:
        title = str(item.get("title") or "").strip()
        url = str(item.get("href") or item.get("url") or "").strip()
        snippet = re.sub(r"\s+", " ", str(item.get("body") or item.get("snippet") or "")).strip()
        if not title or not snippet or not url.startswith(("http://", "https://")) or url in seen:
            continue
        seen.add(url)
        results.append(WebResult(title[:160], url, snippet[:MAX_SNIPPET_CHARS]))
        if len(results) >= max_results:
            break
    return results


def format_results(results: List[WebResult], budget_chars: int) -> str:
    """Numbered block for the prompt, never longer than ``budget_chars``."""
    blocks: List[str] = []
    used = 0
    for number, item in enumerate(results, 1):
        block = f"[{number}] {item.title} — {item.url}\n{item.snippet}"
        if used + len(block) + 2 > budget_chars:
            break
        blocks.append(block)
        used += len(block) + 2
    return "\n\n".join(blocks)


# ------------------------------------------------------------ keyed providers

def _http_client(timeout: float) -> httpx.Client:
    return httpx.Client(timeout=timeout, follow_redirects=False)


def provider_ready(provider: str, api_key: str) -> bool:
    """True when the provider can actually be used with this configuration."""
    if provider == "ddgs":
        return True
    return provider in KEYED_PROVIDERS and bool(str(api_key or "").strip())


def _normalise(items: Any, *, text_of) -> List[WebResult]:
    results: List[WebResult] = []
    seen = set()
    if not isinstance(items, list):
        return results
    for item in items:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        url = str(item.get("url") or "").strip()
        snippet = re.sub(r"\s+", " ", str(text_of(item) or "")).strip()
        if not title or not snippet or not url.startswith(("http://", "https://")) or url in seen:
            continue
        seen.add(url)
        results.append(WebResult(title[:160], url, snippet[:MAX_SNIPPET_CHARS]))
    return results


def _json(response: httpx.Response, provider: str) -> Optional[Dict[str, Any]]:
    if response.status_code != 200:
        # Status only: never the URL, headers or body (they can hold the key/query).
        logger.warning("chat web search provider=%s http=%s", provider, response.status_code)
        return None
    try:
        data = response.json()
    except ValueError:
        logger.warning("chat web search provider=%s returned non-JSON", provider)
        return None
    return data if isinstance(data, dict) else None


def search_tavily(query: str, *, api_key: str, max_results: int, timeout: int) -> List[WebResult]:
    payload = {
        "query": query,
        "search_depth": "basic",
        "max_results": max_results,
        "topic": "general",
        "include_answer": False,
        "include_raw_content": False,
        "include_images": False,
    }
    try:
        with _http_client(timeout) as client:
            response = client.post(
                TAVILY_URL, json=payload,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            )
    except httpx.HTTPError as exc:
        logger.warning("chat web search provider=tavily failed: %s", type(exc).__name__)
        return []
    data = _json(response, "tavily")
    return _normalise((data or {}).get("results"), text_of=lambda item: item.get("content"))[:max_results]


def search_brave(query: str, *, api_key: str, max_results: int, timeout: int, region: str) -> List[WebResult]:
    params: Dict[str, Any] = {
        "q": query, "count": max_results, "text_decorations": "false", "safesearch": "moderate",
    }
    locale = _BRAVE_LOCALE.get(region)
    if locale:
        params["country"], params["search_lang"] = locale
    headers = {"X-Subscription-Token": api_key, "Accept": "application/json"}
    try:
        with _http_client(timeout) as client:
            response = client.get(BRAVE_URL, params=params, headers=headers)
            if response.status_code == 422 and locale:
                # An unsupported country/language pair: retry without the locale.
                params.pop("country", None)
                params.pop("search_lang", None)
                response = client.get(BRAVE_URL, params=params, headers=headers)
    except httpx.HTTPError as exc:
        logger.warning("chat web search provider=brave failed: %s", type(exc).__name__)
        return []
    data = _json(response, "brave")
    items = ((data or {}).get("web") or {}).get("results") if data else None

    def text_of(item: Dict[str, Any]) -> str:
        extras = item.get("extra_snippets")
        extra = extras[0] if isinstance(extras, list) and extras and isinstance(extras[0], str) else ""
        return f"{item.get('description') or ''} {extra}".strip()

    return _normalise(items, text_of=text_of)[:max_results]


def search(
    query: str, *, provider: str, api_key: str, max_results: int, timeout: int, region: str,
) -> List[WebResult]:
    """Blocking search through the configured provider; [] on any failure."""
    query = clean_query(query)
    if not query or not provider_ready(provider, api_key):
        return []
    if provider == "tavily":
        return search_tavily(query, api_key=api_key.strip(), max_results=max_results, timeout=timeout)
    if provider == "brave":
        return search_brave(query, api_key=api_key.strip(), max_results=max_results, timeout=timeout, region=region)
    return search_ddgs(query, max_results=max_results, timeout=timeout, region=region)
