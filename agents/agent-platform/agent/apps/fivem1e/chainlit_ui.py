"""Chainlit UI helpers for the 5M1E Agent (no Chainlit runtime import)."""
from __future__ import annotations

import json
from typing import Any, Optional

from domain.fivem1e.streaming import STEP_LABELS, step_label


def steps_from_tool_calls(tool_calls: Optional[list[dict[str, Any]]]) -> list[dict[str, str]]:
    out = []
    for call in tool_calls or []:
        args = call.get("args") or {}
        try:
            rendered = json.dumps(args, ensure_ascii=False)
            if len(rendered) > 150:
                rendered = rendered[:149] + "…"
        except Exception:  # noqa: BLE001
            rendered = str(args)[:150]
        out.append({
            "name": step_label(str(call.get("tool") or "")),
            "args": rendered,
            "error": call.get("error"),
        })
    return out


def starters() -> list[tuple[str, str]]:
    return [
        (
            "Tìm báo cáo theo mã quản lý",
            "Tìm báo cáo có mã quản lý HB-C04-2512-01",
        ),
        (
            "Chi tiết báo cáo và tiến độ 30 bước",
            "Xem chi tiết và tiến độ 30 bước của báo cáo PCB_5M1E_20251216_0119",
        ),
        (
            "Đếm báo cáo theo hạng",
            "Đếm báo cáo theo hạng",
        ),
    ]


__all__ = ["STEP_LABELS", "starters", "steps_from_tool_calls"]
