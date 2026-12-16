"""GuardRail protocol and language-neutral default nudges."""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

DEFAULT_NUDGE = ("[SYSTEM] No tool has been called yet. Data and actions are only available "
                 "through tools: call the appropriate tool now.")
DEFAULT_DATA_NUDGE = ("[SYSTEM] Documents were retrieved, but the request needs live data or an "
                      "action: call the appropriate data or action tool now.")


@runtime_checkable
class GuardRail(Protocol):
    def check_turn_guard(self, text: str, state: dict[str, Any]) -> str | None: ...

    def should_nudge(self, state: dict[str, Any]) -> str | None: ...

    def is_action_intent(self, text: str) -> bool: ...


class NoOpGuardRail:
    """Default guardrail: never blocks a turn and never asks for a retry."""

    def check_turn_guard(self, text: str, state: dict[str, Any]) -> str | None:
        return None

    def should_nudge(self, state: dict[str, Any]) -> str | None:
        return None

    def is_action_intent(self, text: str) -> bool:
        return False
