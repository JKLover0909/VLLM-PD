"""Cancellation support for a streaming turn."""
from __future__ import annotations

import threading
from contextvars import ContextVar

STEP_LABELS: dict[str, str] = {
    "search_reports": "Tra cứu báo cáo 5M1E",
    "get_report_detail": "Xem chi tiết báo cáo",
    "get_report_timeline": "Xem mốc thời gian báo cáo",
    "list_reports": "Lọc danh sách báo cáo",
    "list_reports_by_step": "Lọc báo cáo theo bước",
    "find_similar_report": "Tìm báo cáo tương tự",
    "lookup_department": "Tra cứu danh mục bộ phận",
    "lookup_change_type": "Tra cứu danh mục loại thay đổi",
    "get_report_codes": "Tra cứu mã bộ phận và loại thay đổi",
    "summarize_report": "Tóm tắt báo cáo",
    "compare_reports": "So sánh báo cáo",
    "count_reports": "Đếm báo cáo theo nhóm",
    "get_overview": "Xem tổng quan báo cáo 5M1E",
}

_CANCEL: ContextVar[threading.Event | None] = ContextVar("fivem1e_cancel", default=None)


class Cancelled(Exception):
    """The user pressed Stop."""


def set_cancel(event: threading.Event | None) -> None:
    _CANCEL.set(event)


def cancelled() -> bool:
    event = _CANCEL.get()
    return event is not None and event.is_set()


CANCEL_CHECKED = ("llm_wait", "tool_start")


def emit(event: dict) -> None:
    if event.get("type") in CANCEL_CHECKED and cancelled():
        raise Cancelled()
    try:
        from langgraph.config import get_stream_writer
        writer = get_stream_writer()
    except Exception:  # noqa: BLE001 — ngoài graph / không stream
        return
    try:
        writer(event)
    except Exception:  # noqa: BLE001
        return


def step_label(tool: str) -> str:
    return STEP_LABELS.get(tool, f"Thực hiện {tool}")
