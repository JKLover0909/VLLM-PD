"""Bộ tool cho Abnormal Agent: lookup, reasoning, kb_tool, navigation, insight_tools, statistics."""
from __future__ import annotations

from . import insight_tools, kb_tool, lookup, navigation, reasoning, registry, statistics
from .registry import TOOLS, get_llm_tools_schema, tool
from .lookup import search_reports, get_report_detail, lookup_process
from .kb_tool import search_knowledge
from .reasoning import find_similar_cases, suggest_5whys_and_countermeasures
from .statistics import get_statistics
from .navigation import navigate_page
from .insight_tools import get_daily_digest, get_stuck_reports

__all__ = [
    "TOOLS",
    "get_llm_tools_schema",
    "tool",
    "search_reports",
    "get_report_detail",
    "lookup_process",
    "search_knowledge",
    "find_similar_cases",
    "suggest_5whys_and_countermeasures",
    "navigate_page",
    "get_daily_digest",
    "get_stuck_reports",
    "get_statistics",
    "lookup",
    "navigation",
    "reasoning",
    "kb_tool",
    "insight_tools",
    "statistics",
]
