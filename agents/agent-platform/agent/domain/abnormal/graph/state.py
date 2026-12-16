"""LangGraph State definition cho Abnormal Agent."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, TypedDict


class AgentState(TypedDict, total=False):
    messages: list[dict[str, Any]]
    answer: str
    tool_calls: list[dict[str, Any]]
    executed_tools: list[dict[str, Any]]
    iterations: int
    steps: list[str]
    pills: list[str]
    nav: Optional[dict[str, Any]]
    error: Optional[str]
    entities: list[str]


@dataclass
class Ctx:
    """Ngữ cảnh một lượt chạy (runtime.context); không bao giờ được checkpoint."""

    history: list[dict[str, Any]] = field(default_factory=list)
    message_id: str = ""
    form_id: Optional[str] = None
    category: Optional[str] = "Q0202-06"
    page: Optional[str] = None
    machine_id: Optional[str] = None
