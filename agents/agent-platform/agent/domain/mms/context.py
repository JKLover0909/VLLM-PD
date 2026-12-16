"""Per-thread context for the MMS Agent: thread id plus the last known anchor."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .client import Anchor


@dataclass
class Ctx:
    thread_id: str
    anchor: Anchor | None = None
    tool_unavailable: bool = False


def new_ctx(thread_id: str) -> Ctx:
    return Ctx(thread_id=thread_id)


def refresh_anchor(ctx: Ctx, client: Any) -> Anchor | None:
    """Refresh ``ctx.anchor`` via the client; keep the previous anchor on failure.

    Never raises: on any exception (e.g. ``MmsViewUnavailable`` from a down
    views API) the previous ``ctx.anchor`` (may be ``None``) is kept and returned.
    """
    try:
        anchor = client.get_anchor()
    except Exception:  # noqa: BLE001 - retention, never raise (brief)
        return ctx.anchor
    ctx.anchor = anchor
    return ctx.anchor
