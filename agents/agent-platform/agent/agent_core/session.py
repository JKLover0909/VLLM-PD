"""Session thread ID validation and idle timeout helpers."""
from __future__ import annotations

import datetime as dt
import re

DEFAULT_IDLE_TTL_SECONDS = 1800
_SESSION_ID_RE = re.compile(r"\A[A-Za-z0-9_-]{1,64}\Z")


def make_thread_id(username: str, channel: str, session_id: str | None = None) -> str:
    """Build a scoped thread ID, validating an optional caller-supplied session_id."""
    if session_id is None or session_id == "":
        return f"{username}:{channel}"
    if not isinstance(session_id, str) or not _SESSION_ID_RE.fullmatch(session_id):
        raise ValueError("invalid session_id")
    return f"{username}:{channel}:{session_id}"


def is_session_stale(
    updated_at_iso: str | None,
    now: dt.datetime | None = None,
    ttl_seconds: int = DEFAULT_IDLE_TTL_SECONDS,
) -> bool:
    """Return True when updated_at_iso is older than ttl_seconds relative to now."""
    if not updated_at_iso:
        return False
    try:
        ts = dt.datetime.fromisoformat(updated_at_iso)
    except (ValueError, TypeError):
        return False

    if now is None:
        now = dt.datetime.now(ts.tzinfo) if ts.tzinfo is not None else dt.datetime.now()
    elif ts.tzinfo is None and now.tzinfo is not None:
        ts = ts.replace(tzinfo=now.tzinfo)
    elif ts.tzinfo is not None and now.tzinfo is None:
        now = now.replace(tzinfo=ts.tzinfo)

    return (now - ts).total_seconds() > ttl_seconds
