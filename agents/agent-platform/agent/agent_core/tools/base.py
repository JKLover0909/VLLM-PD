"""Contracts shared by the engine and concrete toolboxes."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, runtime_checkable

from ..safety.gate import PendingAction


@dataclass
class ToolResult:
    ok: bool = True
    data: Any = None
    error: str | None = None
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FormProps:
    """JSON-serialisable props for a generic action form."""

    kind: str = ""
    title: str = ""
    fields: list[dict] = field(default_factory=list)
    initial: dict = field(default_factory=dict)
    errors: dict = field(default_factory=dict)
    action_id: str | None = None
    submit_label: str = ""
    cancel_label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@runtime_checkable
class BaseToolbox(Protocol):
    pending: dict[str, PendingAction]
    inflight: dict[str, PendingAction]
    uploads: list[dict[str, Any]]

    def call(self, name: str, args: dict[str, Any]) -> Any: ...

    def confirm(self, action_id: str) -> dict[str, Any]: ...

    def reject(self, action_id: str) -> dict[str, Any]: ...
