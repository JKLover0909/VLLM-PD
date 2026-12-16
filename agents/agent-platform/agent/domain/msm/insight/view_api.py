"""Read-only client for the QA-ETL MSM Views API (design 2026-11-25).

Serves the 4 insight views (``data-as-of``, ``equipment-status``,
``calibration-actions``, ``calibration-forecast``) with rows normalized to Oracle
UPPERCASE keys so ``executive_report`` reads them unchanged. A strict allow-list
keeps every other path (including ``bi/*``) unreachable. The API key lives only
in the session header and never appears in logs, ``repr`` or error messages.
"""
from __future__ import annotations

import threading
import time
from typing import Any, Callable

import requests

from .. import config
from .oracle_views import OracleUnavailable

VIEWS = {
    "data_as_of": "data-as-of",
    "equipment_status": "equipment-status",
    "calibration_action": "calibration-actions",
    "calibration_forecast": "calibration-forecast",
}
_ALLOWED_SLUGS = frozenset(VIEWS.values())
_API_BASE = "/api/v1"
_TIMEOUT = (5, 15)   # 5s connect so a dead host falls back to Oracle fast
_PAGE_SIZE = 500     # §2.2 max
_MAX_PAGES = 2000    # §2.2 caps page * page_size at 1,000,000
_MISSING = object()


class ViewApiUnavailable(OracleUnavailable):
    """Views API failed; ``status`` is the HTTP code, ``None`` for network/JSON/malformed."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def normalize_row(row: dict) -> dict:
    """API rows are lowercase snake_case; insight code reads Oracle UPPERCASE keys."""
    if not isinstance(row, dict):
        raise ViewApiUnavailable("Malformed item in view response")
    return {k.upper(): v for k, v in row.items()}


class ViewApiClient:
    """TTL-cached GET client; the whole 4-view snapshot is cached as one unit."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        ttl_s: float | None = None,
        session: Any | None = None,
        clock: Callable[[], float] | None = None,
    ):
        self.base_url = (base_url or config.VIEW_API_URL).rstrip("/")
        self.api_key = api_key if api_key is not None else config.VIEW_API_KEY
        self.ttl_s = float(ttl_s if ttl_s is not None else config.VIEW_CACHE_TTL_S)
        self.clock = clock or time.monotonic
        self.s = session or requests.Session()
        self._lock = threading.RLock()
        self._cache: dict[str, tuple[float, Any]] = {}
        if self.api_key:
            self.s.headers["X-API-Key"] = self.api_key

    def __repr__(self) -> str:  # never the key
        return f"ViewApiClient({self.base_url!r}, configured={bool(self.api_key)}, ttl={self.ttl_s}s)"

    def _get_envelope(self, view: str, params: dict[str, Any]) -> dict:
        try:
            r = self.s.get(
                f"{self.base_url}{_API_BASE}/{view}",
                params=params or None,
                timeout=_TIMEOUT,
            )
        except requests.RequestException as exc:
            raise ViewApiUnavailable(f"Views API request failed: {type(exc).__name__}") from exc
        if r.status_code != 200:
            raise ViewApiUnavailable(f"Views API HTTP {r.status_code}", status=r.status_code)
        try:
            payload = r.json()
        except Exception as exc:
            raise ViewApiUnavailable("Views API response is not JSON") from exc
        if not isinstance(payload, dict):
            raise ViewApiUnavailable("Views API envelope is not an object")
        return payload

    def get(self, view: str, **params: Any) -> dict[str, Any]:
        """GET one page of an allowed view; ``params`` travel as the query string."""
        if view not in _ALLOWED_SLUGS:
            raise ViewApiUnavailable(f"View không được phép: {view}")
        if not self.api_key:
            raise ViewApiUnavailable("MSM_VIEW_API_KEY is not configured")
        with self._lock:
            payload = self._get_envelope(view, params)
            items = payload.get("items")
            if not isinstance(items, list):
                raise ViewApiUnavailable("Views API items is not a list")
            return {**payload, "items": [normalize_row(item) for item in items]}

    def fetch_all_views(self) -> dict[str, list[dict]]:
        """All 4 views as one TTL-cached snapshot keyed by the Oracle view aliases."""
        with self._lock:
            now = self.clock()
            cached = self._cache.get("all")
            if cached is not None and now - cached[0] < self.ttl_s:
                return cached[1]
            result: dict[str, list[dict]] = {}
            for key, slug in VIEWS.items():
                if slug == "data-as-of":
                    result[key] = self.get(slug)["items"]  # §4.10: no page/page_size/fields
                else:
                    result[key] = self._paginate(slug)
            self._cache["all"] = (now, result)
            return result

    def _paginate(self, slug: str) -> list[dict]:
        collected: list[dict] = []
        page = 1
        as_of: Any = _MISSING
        while True:
            payload = self.get(slug, page=page, page_size=_PAGE_SIZE)
            current = payload.get("as_of_date")
            if as_of is not _MISSING and current != as_of:
                raise ViewApiUnavailable("as_of_date changed during pagination")
            as_of = current
            collected.extend(payload["items"])
            total = payload.get("total")
            if total is not None and len(collected) >= total:
                break
            if len(payload["items"]) < _PAGE_SIZE:
                break
            page += 1
            if page > _MAX_PAGES:
                raise ViewApiUnavailable("Views API pagination exceeded page cap")
        return collected
