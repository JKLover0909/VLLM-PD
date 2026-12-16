"""Sự kiện tiến trình phát từ trong agent khi chạy SSE streaming.

Quy tắc:
- Không bao giờ phát câu trả lời thô chưa guard.
- Nút Dừng: cờ hủy đặt theo lượt; emit chặn ngay trước bước tiến trình tiếp theo.
"""
from __future__ import annotations

import threading
from contextvars import ContextVar
from typing import Optional

STEP_LABELS: dict[str, str] = {
    "list_reports": "Đang tìm kiếm báo cáo bất thường",
    "get_form": "Đang đọc chi tiết phiếu bất thường",
    "get_processes": "Đang tra cứu danh mục công đoạn",
    "get_machines": "Đang tra cứu danh mục thiết bị",
    "search_kb": "Đang tìm kiếm tài liệu nghiệp vụ",
    "get_stuck_reports": "Đang rà soát các phiếu bị nghẽn",
    "get_daily_digest": "Đang tổng hợp báo cáo sự cố",
    "check_permission": "Đang kiểm tra quyền hạn xử lý",
}

_CANCEL: ContextVar[Optional[threading.Event]] = ContextVar("abnormal_cancel", default=None)


class Cancelled(Exception):
    """Lượt bị người dùng dừng (nút Dừng)."""


def set_cancel(event: Optional[threading.Event]) -> None:
    _CANCEL.set(event)


def cancelled() -> bool:
    event = _CANCEL.get()
    return event is not None and event.is_set()


def step_label(tool: str, args: Optional[dict] = None) -> str:
    """Vietnamese progress label for one tool call (SSE tool_start/tool_end)."""
    # Local import avoids an import cycle: graph.nodes imports emit from here.
    from .graph.nodes import _format_step
    return _format_step({"tool": tool, "args": args or {}})


def emit(event: dict) -> None:
    if event.get("type") in ("llm_wait", "tool_start") and cancelled():
        raise Cancelled()
    try:
        from langgraph.config import get_stream_writer
        writer = get_stream_writer()
        writer(event)
    except Exception:
        return
