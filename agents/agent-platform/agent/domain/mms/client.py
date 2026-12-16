"""Read-only client for the MMS views HTTP API (contract 2026-12-10).

Mirrors the MSM views client (``domain/msm/insight/view_api.py``): a strict
slug/parameter allow-list, the API key only in the session header (never in
logs, ``repr`` or error messages), and typed errors. Rows pass through
unchanged (lowercase snake_case). Construction never raises for an unset
base URL — the typed error surfaces on use, so an unconfigured client can
still be built (e.g. for /health).
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Callable

import requests

from . import config

VIEW_SLUGS: dict[str, str] = {
    "data_as_of": "data-as-of",
    "machines": "machines",
    "machine_current_state": "machine-current-state",
    "downtime": "downtime",
    "downtime_reason_daily": "downtime-reason-daily",
    "output_shift": "output-shift",
    "oee_daily": "oee-daily",
    "availability_daily": "availability-daily",
    "monitor_points": "monitor-points",
    "monitor_latest": "monitor-latest",
    "monitor_out_of_spec": "monitor-out-of-spec",
    "pm_tasks": "pm-tasks",
    "pm_overdue": "pm-overdue",
    "pm_completion_monthly": "pm-completion-monthly",
    "work_orders": "work-orders",
    "wo_daily_reports": "wo-daily-reports",
    "material_usage": "material-usage",
}

# Wire params per slug, exactly per the contract table (2026-12-10).
PARAM_ALLOWLIST: dict[str, frozenset[str]] = {
    "data-as-of": frozenset(),
    "machines": frozenset({"query", "machine_type_id", "active_only", "page", "page_size"}),
    "machine-current-state": frozenset({"machine_id", "page", "page_size"}),
    "downtime": frozenset({"machine_id", "from_date", "to_date", "page", "page_size"}),
    "downtime-reason-daily": frozenset({"machine_id", "from_date", "to_date", "page", "page_size"}),
    "output-shift": frozenset({"machine_id", "from_date", "to_date", "page", "page_size"}),
    "oee-daily": frozenset({"machine_id", "from_date", "to_date", "page", "page_size"}),
    "availability-daily": frozenset({"machine_id", "from_date", "to_date", "page", "page_size"}),
    "monitor-points": frozenset({"label", "command_code", "page", "page_size"}),
    "monitor-latest": frozenset({"machine_id", "command_code", "page", "page_size"}),
    "monitor-out-of-spec": frozenset(
        {"machine_id", "command_code", "label", "from_date", "to_date", "page", "page_size"}
    ),
    "pm-tasks": frozenset(
        {"machine_id", "status_code", "overdue_only", "from_date", "to_date", "page", "page_size"}
    ),
    "pm-overdue": frozenset({"machine_id", "from_date", "to_date", "page", "page_size"}),
    "pm-completion-monthly": frozenset({"month", "machine_id", "page", "page_size"}),
    "work-orders": frozenset({"machine_id", "status_code", "overdue_only", "wo_code", "page", "page_size"}),
    "wo-daily-reports": frozenset({"wo_code", "machine_id", "page", "page_size"}),
    "material-usage": frozenset({"month", "machine_id", "material_id", "page", "page_size"}),
}

_API_BASE = "/api/v1"
_TIMEOUT = (5, 15)
_PAGE_SIZE = 500
_MAX_PAGES = 2000
_MISSING = object()
# Live server (verified 2026-12-11): list envelopes have no "data_max_at"
# key (it comes from the data-as-of anchor) and carry an extra "view" key,
# which is ignored. These five keys are required on every list response.
_ENVELOPE_KEYS = frozenset({"items", "total", "page", "page_size", "as_of_date"})

class MmsViewUnavailable(Exception):
    """Views API unavailable/invalid; ``status`` is the HTTP code, ``None`` otherwise."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class MmsBadParams(ValueError):
    """Unknown slug parameter for the slug (raised before any HTTP)."""


@dataclass(frozen=True)
class Anchor:
    as_of_date: date
    data_max_at: datetime
    extracted_at: datetime | None


def _present(params: dict[str, Any], key: str) -> bool:
    return key in params and params[key] is not None and params[key] != ""


def _overdue_is_true(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def _check_guarded(slug: str, params: dict[str, Any]) -> None:
    if slug == "downtime":
        missing = [k for k in ("machine_id", "from_date", "to_date") if not _present(params, k)]
        if missing:
            raise MmsBadParams(f"Tham số bắt buộc cho downtime: {', '.join(missing)}")
    elif slug == "pm-tasks":
        if _overdue_is_true(params.get("overdue_only")):
            return
        if any(_present(params, k) for k in ("machine_id", "status_code", "from_date", "to_date")):
            return
        raise MmsBadParams(
            "Tham số bắt buộc cho pm-tasks: ít nhất một trong "
            "machine_id, status_code, from_date, to_date, overdue_only=true"
        )
    elif slug == "monitor-latest":
        if any(_present(params, k) for k in ("machine_id", "command_code")):
            return
        raise MmsBadParams("Tham số bắt buộc cho monitor-latest: machine_id hoặc command_code")


def _parse_anchor_datetime(value: Any, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise MmsViewUnavailable(f"MMS views API anchor field {field} is malformed")
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError as exc:
        raise MmsViewUnavailable(f"MMS views API anchor field {field} is malformed") from exc


def _parse_anchor(payload: dict) -> Anchor:
    if "as_of_date" not in payload or "data_max_at" not in payload:
        raise MmsViewUnavailable("MMS views API anchor is missing as_of_date/data_max_at")
    raw_date = payload["as_of_date"]
    if not isinstance(raw_date, str):
        raise MmsViewUnavailable("MMS views API anchor field as_of_date is malformed")
    try:
        as_of = date.fromisoformat(raw_date.strip())
    except ValueError as exc:
        raise MmsViewUnavailable("MMS views API anchor field as_of_date is malformed") from exc
    data_max_at = _parse_anchor_datetime(payload["data_max_at"], "data_max_at")
    raw_extracted = payload.get("extracted_at")
    extracted_at = (
        None if raw_extracted is None else _parse_anchor_datetime(raw_extracted, "extracted_at")
    )
    return Anchor(as_of_date=as_of, data_max_at=data_max_at, extracted_at=extracted_at)


class MmsViewClient:
    """GET client for the allowed MMS view slugs; defaults come from config."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        ttl_s: float | None = None,
        session: Any | None = None,
        clock: Callable[[], float] | None = None,
    ):
        self.base_url = (base_url if base_url is not None else config.VIEW_API_URL).rstrip("/")
        self.api_key = api_key if api_key is not None else config.VIEW_API_KEY
        self.ttl_s = float(ttl_s if ttl_s is not None else config.VIEW_CACHE_TTL_S)
        self.clock = clock or time.monotonic
        self.s = session or requests.Session()
        self._lock = threading.RLock()
        self._anchor_cache: tuple[Anchor, float] | None = None
        self._last_anchor: Anchor | None = None
        if self.api_key:
            self.s.headers["X-API-Key"] = self.api_key

    def __repr__(self) -> str:  # never the key
        return f"MmsViewClient({self.base_url!r}, configured={bool(self.api_key)}, ttl={self.ttl_s}s)"

    def _get_envelope(self, slug: str, params: dict[str, Any]) -> dict:
        try:
            r = self.s.get(
                f"{self.base_url}{_API_BASE}/{slug}",
                params=params or None,
                timeout=_TIMEOUT,
            )
        except requests.RequestException as exc:
            raise MmsViewUnavailable(f"MMS views API request failed: {type(exc).__name__}") from exc
        if r.status_code != 200:
            raise MmsViewUnavailable(f"MMS views API HTTP {r.status_code}", status=r.status_code)
        try:
            payload = r.json()
        except Exception as exc:
            raise MmsViewUnavailable("MMS views API response is not JSON") from exc
        if not isinstance(payload, dict):
            raise MmsViewUnavailable("MMS views API envelope is not an object")
        return payload

    @property
    def last_anchor(self) -> Anchor | None:
        """Most recent successful anchor; retained beyond TTL and failed refreshes."""
        return self._last_anchor

    def _require_configured(self) -> None:
        # API key is optional: the server only requires it when configured
        # there (specs/026-mms-db-design/api.md §1); a 401 from a
        # key-requiring server surfaces as typed unavailable in _get_envelope.
        if not self.base_url:
            raise MmsViewUnavailable("MMS_VIEW_API_URL is not configured")

    def _validate_params(self, slug: str, params: dict[str, Any]) -> None:
        if slug not in PARAM_ALLOWLIST:
            raise MmsViewUnavailable(f"View không được phép: {slug}")
        unknown = set(params) - PARAM_ALLOWLIST[slug]
        if unknown:
            raise MmsBadParams(f"Tham số không được phép cho {slug}: {', '.join(sorted(unknown))}")
        _check_guarded(slug, params)

    def get_anchor(self, *, force: bool = False) -> Anchor:
        """GET the data-as-of anchor, TTL-cached; sets ``last_anchor`` on success."""
        with self._lock:
            if not force and self._anchor_cache is not None:
                anchor, fetched_at = self._anchor_cache
                if self.clock() - fetched_at < self.ttl_s:
                    return anchor
            self._require_configured()
            payload = self._get_envelope("data-as-of", {})
            anchor = _parse_anchor(payload)
            self._anchor_cache = (anchor, self.clock())
            self._last_anchor = anchor
            return anchor

    def get(self, slug: str, **params: Any) -> dict:
        """GET one page of an allowed list slug; rows pass through unchanged."""
        self._validate_params(slug, params)
        self._require_configured()
        if slug == "data-as-of":
            raise MmsViewUnavailable("data-as-of is served by get_anchor(), not get()")
        with self._lock:
            payload = self._get_envelope(slug, params)
            missing = _ENVELOPE_KEYS - payload.keys()
            if missing:
                raise MmsViewUnavailable(
                    f"MMS views API envelope missing keys: {', '.join(sorted(missing))}"
                )
            if not isinstance(payload["items"], list):
                raise MmsViewUnavailable("MMS views API items is not a list")
            total = payload["total"]
            if isinstance(total, bool) or not isinstance(total, int):
                raise MmsViewUnavailable("MMS views API total is not an integer")
            return payload

    def fetch_all(self, slug: str, **params: Any) -> list[dict]:
        """GET every page of a list slug; fails if ``as_of_date`` drifts mid-fetch."""
        self._validate_params(slug, params)
        if slug == "data-as-of":
            raise MmsViewUnavailable("data-as-of is served by get_anchor(), not get()")
        try:
            page_size = int(params.get("page_size", _PAGE_SIZE))
        except (TypeError, ValueError):
            page_size = _PAGE_SIZE
        if page_size < 1:
            page_size = _PAGE_SIZE
        collected: list[dict] = []
        page = 1
        as_of: Any = _MISSING
        while True:
            payload = self.get(slug, **{**params, "page": page, "page_size": page_size})
            current = payload.get("as_of_date")
            if as_of is not _MISSING and current != as_of:
                raise MmsViewUnavailable("as_of_date changed during pagination")
            as_of = current
            items = payload["items"]
            collected.extend(items)
            total = payload.get("total")
            if total is not None and len(collected) >= total:
                break
            if len(items) < page_size:
                break
            page += 1
            if page > _MAX_PAGES:
                raise MmsViewUnavailable("MMS views API pagination exceeded page cap")
        return collected
