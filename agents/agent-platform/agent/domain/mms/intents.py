"""Intent routing for the MMS Agent (phase 1: pass-through).

Importing ``domain.mms.tools.read`` registers the read tools as a side
effect; the whitelist is then every registered tool. No deterministic
routing beyond the code planner (design settlement).
"""
from __future__ import annotations

import domain.mms.tools.read  # noqa: F401 - side effect: registers tools in TOOLS

from .tools.registry import TOOLS

READ_WHITELIST = frozenset(TOOLS)


def route_hint(text: str) -> None:
    """Pass-through stub: phase 1 has no deterministic routing."""
    return None
