"""Cancellation support for a streaming turn."""
from __future__ import annotations

import threading
from contextvars import ContextVar

STEP_LABELS: dict[str, str] = {
    "search_machines": "Tìm máy",
    "get_machine_current_state": "Xem trạng thái máy",
    "get_downtime": "Tra dừng máy",
    "get_output_and_oee": "Xem sản lượng/OEE",
    "get_availability": "Xem tỉ lệ chạy máy",
    "get_monitor": "Xem điểm đo",
    "get_pm_tasks": "Tra task bảo trì",
    "get_pm_overdue": "Đếm task quá hạn",
    "get_pm_completion": "Xem hoàn thành bảo trì",
    "get_work_orders": "Tra work order",
    "get_material_usage": "Tra vật tư tiêu thụ",
}

_CANCEL: ContextVar[threading.Event | None] = ContextVar("mms_cancel", default=None)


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
    except Exception:  # noqa: BLE001 — outside the graph / not streaming
        return
    try:
        writer(event)
    except Exception:  # noqa: BLE001
        return


def step_label(tool: str) -> str:
    return STEP_LABELS.get(tool, f"Thực hiện {tool}")
