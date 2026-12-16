"""Relative month phrase resolution using plain calendar arithmetic."""
from __future__ import annotations

import datetime
import re

_PATTERNS = (
    (re.compile(r"\btháng\s+(?:này|nay)\b"), 0),
    (re.compile(r"\btháng\s+(?:trước|vừa\s+rồi|qua)\b"), -1),
    (re.compile(r"\btháng\s+(?:sau|tới)\b"), 1),
)


def resolve_relative_month(text: str, ref_date: datetime.datetime) -> str | None:
    """Resolve a relative month phrase to ``YYYY-MM``; ``None`` when not relative."""
    lowered = str(text or "").lower()
    for pattern, delta in _PATTERNS:
        if not pattern.search(lowered):
            continue
        total_months = ref_date.year * 12 + (ref_date.month - 1) + delta
        year, month = divmod(total_months, 12)
        return f"{year:04d}-{month + 1:02d}"
    return None
