"""Cancellation and progress events for a running graph turn.

Progress events are emitted with ``stream_mode="custom"``. Emitting is a no-op
outside a streaming context, so the same nodes work with ``invoke`` and
``stream``. A cancellation event stops the turn before the next progress step.
"""
from __future__ import annotations

import threading
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Callable, Mapping

_CANCEL: ContextVar[threading.Event | None] = ContextVar("agent_cancel", default=None)

CANCEL_CHECKED_EVENTS = frozenset({"llm_wait", "tool_start"})


class Cancelled(Exception):
    """The current turn was stopped by the user; nothing may be written."""


def set_cancel(event: threading.Event | None) -> None:
    """Bind (or clear) the cancellation event for the current turn."""
    _CANCEL.set(event)


def cancelled() -> bool:
    event = _CANCEL.get()
    return event is not None and event.is_set()


def step_label(tool: str, args: dict | None = None,
               labels: Mapping[str, str] | None = None) -> str:
    """Human label for a tool call; the domain supplies the label mapping."""
    del args  # part of the signature so domain labels can inspect arguments later
    return (labels or {}).get(tool, tool)


def emit(event: dict, writer: Callable[[dict], None] | None = None) -> None:
    """Send one progress event; raise :class:`Cancelled` before a checked step."""
    if event.get("type") in CANCEL_CHECKED_EVENTS and cancelled():
        raise Cancelled()
    if writer is None:
        try:
            from langgraph.config import get_stream_writer
            writer = get_stream_writer()
        except Exception:  # noqa: BLE001 - outside a graph / not streaming
            return
    try:
        writer(event)
    except Exception:  # noqa: BLE001 - progress reporting must never break a turn
        return


@dataclass
class StreamContext:
    """Cancellation event plus the progress emitter for one turn."""

    cancel: threading.Event | None = None
    labels: Mapping[str, str] = field(default_factory=dict)
    writer: Callable[[dict], None] | None = None

    def bind(self) -> "StreamContext":
        set_cancel(self.cancel)
        return self

    def unbind(self) -> None:
        set_cancel(None)

    def cancelled(self) -> bool:
        return cancelled()

    def check(self) -> None:
        if self.cancelled():
            raise Cancelled()

    def emit(self, event: dict) -> None:
        emit(event, writer=self.writer)

    def label(self, tool: str, args: dict | None = None) -> str:
        return step_label(tool, args, self.labels)

    def __enter__(self) -> "StreamContext":
        return self.bind()

    def __exit__(self, *_exc) -> None:
        self.unbind()
