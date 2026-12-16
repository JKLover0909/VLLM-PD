"""LangGraph state for the MMS Agent (phase 1: no transcript/views/entities)."""
from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    messages: list[dict[str, Any]]
    question: str
    answer: str
    tool_calls: list[dict[str, Any]]
    executed_tools: list[dict[str, Any]]
    iterations: int
    retried: bool
    steps: list[str]
    history: list[dict[str, Any]]
    anchor_at: str
    anchor_date: str
    tool_unavailable: bool
    ui_language: str
