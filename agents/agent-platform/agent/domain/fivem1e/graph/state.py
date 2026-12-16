"""LangGraph state for the 5M1E Agent."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypedDict


@dataclass
class Ctx:
    """Per-run context passed with ``context=``; never checkpointed.

    ``ctx is None`` means the thread has no transcript rows yet: the graph falls
    back to the legacy checkpointed ``history``.
    """

    ctx: list[dict[str, Any]] | None = None
    ctx_prefix: list[dict[str, Any]] = field(default_factory=list)
    views_delivered: bool = False


class AgentState(TypedDict, total=False):
    messages: list[dict[str, Any]]
    question: str
    history: list[dict[str, Any]]
    answer: str
    tool_calls: list[dict[str, Any]]
    executed_tools: list[dict[str, Any]]
    iterations: int
    steps: list[str]
    retried: bool
    forced: bool
    followup_ask: bool
    entities: list[str]
    seen_ids: list[str]
    scope: dict[str, str]
    pills: list[str]
