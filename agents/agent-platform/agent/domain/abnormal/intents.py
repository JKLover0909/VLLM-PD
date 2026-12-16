"""Định tuyến tất định (code-driven) cho các yêu cầu đọc phổ biến; None thì LLM tự quyết."""
from __future__ import annotations

import re
from typing import Any

from agent_core.routing import finalize

from .domain import category_for
from .guards import ARBITRARY_WORDS
from .rules import _fold

READ_WHITELIST = frozenset({
    "search_reports",
    "get_report_detail",
    "search_knowledge",
    "lookup_process",
    "find_similar_cases",
    "suggest_5whys_and_countermeasures",
    "navigate_page",
    "get_daily_digest",
    "get_stuck_reports",
})

FORM_ID_RE = re.compile(r"Q0202-(?:06|07)-\d{8}-\d{4}")
_DIGEST_RE = re.compile(r"bản\s+tin|tổng\s+hợp\s+tình\s+hình")
_STUCK_RE = re.compile(r"tồn\s+đọng|bị\s+kẹt")
_MAX_CALLS = 4


def _is_arbitrary(text: str) -> bool:
    # guards.is_arbitrary_request so với từ chưa bỏ dấu, ở đây fold cả hai phía để khớp đúng.
    f = _fold(text)
    return any(_fold(w) in f for w in ARBITRARY_WORDS)


def plan_route(text: str, resolved_form_ids: list[str]) -> list[dict[str, Any]] | None:
    """Kế hoạch gọi tool tất định cho yêu cầu đọc; chỉ tool trong READ_WHITELIST."""
    t = str(text or "")

    seen: set[str] = set()
    fids: list[str] = []
    for fid in (*FORM_ID_RE.findall(t), *(resolved_form_ids or [])):
        fid = str(fid).strip()
        if fid and FORM_ID_RE.fullmatch(fid) and fid not in seen:
            seen.add(fid)
            fids.append(fid)

    specs: list[dict[str, Any]] = []
    if fids:
        for fid in fids[:_MAX_CALLS]:
            specs.append({
                "tool": "get_report_detail",
                "args": {"form_id": fid, "category": category_for(fid)[0]},
            })
    elif _DIGEST_RE.search(t):
        specs.append({"tool": "get_daily_digest", "args": {}})
    elif _STUCK_RE.search(t):
        specs.append({"tool": "get_stuck_reports", "args": {}})
    elif _is_arbitrary(t):
        specs.append({"tool": "search_reports", "args": {"limit": 5}})

    if not specs:
        return None
    result = finalize(specs, allowed=READ_WHITELIST, max_calls=_MAX_CALLS)
    calls = [{"tool": c.tool, "args": c.args} for c in result.calls]
    return calls or None
