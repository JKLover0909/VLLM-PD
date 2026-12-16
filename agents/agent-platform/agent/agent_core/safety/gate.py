"""Two-step confirm-before-write safety contracts."""
from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from .. import config


@dataclass
class ActionStep:
    api: str
    verb: str
    payload: dict[str, Any]
    why: str


def new_id() -> str:
    return uuid.uuid4().hex[:8]


def _created_now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


@dataclass
class PendingAction:
    kind: str
    entity_id: str
    summary: str
    steps: list[ActionStep]
    verify: Callable[[Any], dict[str, Any]] | None
    planner: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    note_suffix: str = ""
    id: str = field(default_factory=new_id)
    created: str = field(default_factory=_created_now)

    @property
    def machine_id(self) -> str:
        """Backward-compatible alias for existing callers; new code uses ``entity_id``."""
        return self.entity_id

    @machine_id.setter
    def machine_id(self, value: str) -> None:
        self.entity_id = value


def expires_at(created: str, ttl_min: int | None = None) -> str:
    """Expiry timestamp of a pending card (creation time + TTL minutes)."""
    ttl = config.AGENT_PENDING_TTL_MIN if ttl_min is None else ttl_min
    return (dt.datetime.fromisoformat(created) + dt.timedelta(minutes=ttl)).isoformat()


class SafetyGate(Protocol):
    def replan(self, client: Any, action: PendingAction) -> PendingAction: ...

    def fingerprint(self, action: PendingAction, volatile_keys: set[str]) -> list[tuple]: ...

    def execute(self, client: Any, action: PendingAction) -> dict[str, Any]: ...

    def verify(self, client: Any, action: PendingAction) -> dict[str, Any]: ...
