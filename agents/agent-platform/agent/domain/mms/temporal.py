"""Anchor-relative date resolution for the MMS domain.

All relative dates derive from the anchor's ``as_of_date`` (the mart's
``data_max_at`` date, already on the Asia/Ho_Chi_Minh calendar) — never
from the session date. Arithmetic stays on ``date`` objects; no tz
conversion is needed or performed.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta

from .client import Anchor


def parse_day(s: str) -> date:
    """Parse a strict ``YYYY-MM-DD`` day; anything else raises ValueError."""
    if not isinstance(s, str):
        raise ValueError(f"expected YYYY-MM-DD string, got {type(s).__name__}")
    try:
        parsed = datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError:
        raise ValueError(f"expected YYYY-MM-DD date, got {s!r}") from None
    if parsed.isoformat() != s:
        raise ValueError(f"expected YYYY-MM-DD date, got {s!r}")
    return parsed


def relative_range(kind: str, anchor: Anchor) -> tuple[date, date]:
    """Inclusive ``(from_date, to_date)`` for ``kind``, relative to the anchor."""
    as_of = anchor.as_of_date
    if kind == "today":
        return (as_of, as_of)
    if kind == "yesterday":
        yesterday = as_of - timedelta(days=1)
        return (yesterday, yesterday)
    if kind == "last_7d":
        return (as_of - timedelta(days=6), as_of)
    if kind == "this_month":
        return (as_of.replace(day=1), as_of)
    if kind == "last_month":
        last_day = as_of.replace(day=1) - timedelta(days=1)
        return (last_day.replace(day=1), last_day)
    raise ValueError(f"unknown relative range kind: {kind!r}")


def month_of(anchor: Anchor, offset: int = 0) -> str:
    """``YYYY-MM`` of the anchor month plus ``offset`` months (year-safe)."""
    total = anchor.as_of_date.year * 12 + (anchor.as_of_date.month - 1) + offset
    year, month_index = divmod(total, 12)
    return f"{year:04d}-{month_index + 1:02d}"
