"""Read-only client for the 5M1E catalog API (Tier B, design 2026-11-25).

System-wide aggregates only; it never filters by web user, so it must not answer
"which reports can I see" (design R1/R3). A strict allow-list keeps the PII views
(``history-bi``, ``mail-bi``, ``people-change-bi``) unreachable. The API key lives
only in the session header and never in logs, ``repr`` or error messages.
"""
from __future__ import annotations

import threading
import time
from typing import Any, Callable

import requests

from . import config
from .client import Fivem1eApiError

ALLOWED_VIEWS = frozenset({
    "report-progress",
    "step-progress",
    "step-performance",
    "volume-monthly",
    "workload-by-person",
    "data-as-of",
    "step-def",
    "department",
})
_API_BASE = "/api/v1/5m1e"


class CatalogDisabled(RuntimeError):
    """``CATALOG_API_KEY`` is empty; the catalog insight tools are off."""


def enabled() -> bool:
    """True when the catalog is configured (read at call time so tests can flip it)."""
    return bool(config.CATALOG_API_KEY)


class CatalogClient:
    """TTL-cached GET client for the allowed catalog views.

    :meth:`get` returns ``{view, rows, total, as_of_date, source_lag_days, data_status}``;
    ``as_of_date``/``source_lag_days``/``data_status`` come from ``data-as-of`` (C8), with the
    envelope values as fallback when that view is empty.
    """

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        ttl_s: float | None = None,
        session: Any | None = None,
        clock: Callable[[], float] | None = None,
    ):
        self.base_url = (base_url or config.CATALOG_URL).rstrip("/")
        self.api_key = api_key if api_key is not None else config.CATALOG_API_KEY
        self.ttl_s = float(ttl_s if ttl_s is not None else config.CATALOG_CACHE_TTL_S)
        self.clock = clock or time.monotonic
        self.s = session or requests.Session()
        self._lock = threading.RLock()
        self._cache: dict[tuple, tuple[float, dict]] = {}
        if self.api_key:
            self.s.headers["X-API-Key"] = self.api_key

    def __repr__(self) -> str:  # never the key
        return f"CatalogClient({self.base_url!r}, ttl={self.ttl_s}s)"

    def enabled(self) -> bool:
        return bool(self.api_key)

    def _fetch(self, view: str, params: dict[str, Any]) -> dict:
        """GET one view envelope with TTL caching; params travel as the query string."""
        key = (view, tuple(sorted((k, str(v)) for k, v in params.items())))
        now = self.clock()
        cached = self._cache.get(key)
        if cached is not None and now - cached[0] < self.ttl_s:
            return cached[1]
        r = self.s.get(
            f"{self.base_url}{_API_BASE}/{view}",
            params=params or None,
            timeout=15,
        )
        if r.status_code != 200:
            raise Fivem1eApiError(
                f"Catalog HTTP {r.status_code}: {str(getattr(r, 'text', ''))[:200]}"
            )
        try:
            payload = r.json()
        except Exception as exc:
            raise Fivem1eApiError("Phản hồi catalog không phải JSON") from exc
        if not isinstance(payload, dict):
            raise Fivem1eApiError("Phản hồi catalog không đúng định dạng")
        self._cache[key] = (now, payload)
        return payload

    def _as_of(self) -> dict[str, Any]:
        """C8: ``{as_of_date, source_lag_days, status}`` from the single-row data-as-of view."""
        items = self._fetch("data-as-of", {}).get("items") or []
        row = items[0] if isinstance(items, list) and items and isinstance(items[0], dict) else {}
        envelope = self._cache.get(("data-as-of", ()), (0.0, {}))[1]
        return {
            "as_of_date": row.get("AS_OF_DATE") or envelope.get("as_of_date"),
            "source_lag_days": row.get("SOURCE_LAG_DAYS"),
            "status": row.get("STATUS") or envelope.get("data_status"),
        }

    def get(self, view: str, **params: Any) -> dict[str, Any]:
        if view not in ALLOWED_VIEWS:
            raise Fivem1eApiError(f"View catalog không được phép: {view}")
        if not self.enabled():
            raise CatalogDisabled("Thiếu FIVEM1E_CATALOG_API_KEY; catalog bị tắt")
        with self._lock:
            payload = self._fetch(view, params)
            as_of = self._as_of()
        rows = payload.get("items")
        if not isinstance(rows, list):
            raise Fivem1eApiError("Dữ liệu catalog không đúng định dạng")
        return {
            "view": view,
            "rows": rows,
            "total": payload.get("total"),
            "as_of_date": as_of["as_of_date"],
            "source_lag_days": as_of["source_lag_days"],
            "data_status": as_of["status"],
        }
