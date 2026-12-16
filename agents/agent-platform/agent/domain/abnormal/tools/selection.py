"""Lựa chọn tool động (Dynamic Tool Selection) cho Abnormal Agent."""
from __future__ import annotations

import re
from typing import Sequence

from agent_core.retrieval.tool_retriever import ToolRetriever
from ..rules import _fold
from .registry import get_llm_tools_schema

_RETRIEVER: ToolRetriever | None = None


def get_tool_retriever() -> ToolRetriever:
    global _RETRIEVER
    if _RETRIEVER is None:
        _RETRIEVER = ToolRetriever(get_llm_tools_schema())
    return _RETRIEVER


NAV_INTENT_RE = re.compile(r"^(?:mở|vào|chuyển\s+đến|xem\s+màn\s+hình|đi\s+tới)\b", re.I)
SUMMARY_QUERY_RE = re.compile(r"tóm\s+tắt\s+(?:trang|màn\s+hình|tình\s+hình|sự\s+cố|báo\s+cáo)", re.I)
STATS_RE = re.compile(
    r"thong\s*ke|theo\s+(?:ma\s+)?(?:san\s+pham|thiet\s+bi|may)|may\s+nao\s+nhieu"
)


def select_tools(text: str, form_id: str | None = None) -> list[str]:
    """Chọn tập tool trọng tâm phù hợp với câu hỏi và ngữ cảnh người dùng."""
    mandatory = {"search_reports", "search_knowledge"}
    if form_id:
        mandatory.add("get_report_detail")

    if NAV_INTENT_RE.search(text.strip()):
        mandatory.add("navigate_page")

    if STATS_RE.search(_fold(text)):
        mandatory.add("get_statistics")

    retriever = get_tool_retriever()
    retrieved = retriever.retrieve(text, limit=3)

    chosen = set(mandatory)
    for t in retrieved:
        if len(chosen) >= 5:
            break
        chosen.add(t)

    canonical_order = [
        "search_reports",
        "get_statistics",
        "get_report_detail",
        "search_knowledge",
        "lookup_process",
        "find_similar_cases",
        "suggest_5whys_and_countermeasures",
        "navigate_page",
        "get_daily_digest",
        "get_stuck_reports",
    ]
    return [name for name in canonical_order if name in chosen]
