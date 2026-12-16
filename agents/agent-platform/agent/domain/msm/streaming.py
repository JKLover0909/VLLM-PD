"""Sự kiện tiến trình phát từ trong graph khi chạy `graph.stream(stream_mode="custom")` (002 luồng C).

`emit` an toàn khi gọi ngoài graph hoặc khi chạy `invoke` (không làm gì).
Quy tắc an toàn: KHÔNG bao giờ phát chữ câu trả lời chưa qua guard — sự kiện `answer` chỉ được phát ở nút `answer`.
Nút dừng: cờ huỷ đặt theo lượt (C5); `emit` chặn ngay trước bước tiến trình kế tiếp.
"""
from __future__ import annotations

import threading
from contextvars import ContextVar

STEP_LABELS: dict[str, str] = {
    "get_overview": "Đang xem tổng quan",
    "search_machines": "Đang tìm máy",
    "get_machine_detail": "Đang xem chi tiết máy",
    "get_calibration_plan": "Đang xem kế hoạch hiệu chuẩn",
    "get_msa_plan": "Đang xem kế hoạch MSA",
    "get_daily_digest": "Đang lấy bản tin hôm nay",
    "find_person": "Đang tìm người phụ trách",
    "get_alert_recipients": "Đang lấy danh sách nhận cảnh báo",
    "read_uploaded_certificate": "Đang đọc chứng chỉ",
    "propose_calibration_from_certificate": "Đang soạn nhập hiệu chuẩn từ chứng chỉ",
    "check_permission": "Đang kiểm tra quyền",
    "search_docs": "Đang tìm tài liệu",
    "navigate_page": "Đang chuyển màn hình",
    "switch_language": "Đang đổi ngôn ngữ",
    "browser_history": "Đang điều hướng trình duyệt",
    "table_action": "Đang thao tác bảng",
    "menu_action": "Đang thao tác thanh menu",
    "point_element": "Đang chỉ vị trí phần tử",
    "notifications_panel": "Đang thao tác bảng thông báo",
    "menu_search": "Đang tìm kiếm trong menu",
    "logout_site": "Đang chuẩn bị đăng xuất",
    "mark_notifications_read": "Đang đánh dấu đã đọc thông báo",
    "list_departments": "Đang lấy danh sách bộ phận",
    "get_stuck_items": "Đang tìm việc bị kẹt",
    "compare_groups": "Đang so sánh nhóm",
    "get_department_profile": "Đang tổng hợp hồ sơ bộ phận",
    "get_executive_report": "Đang lập báo cáo điều hành",
    "get_urgent_actions": "Đang lấy việc khẩn cấp",
    "get_workload_forecast": "Đang dự báo tải 12 tháng",
    "suggest_machine_id": "Đang gợi ý mã máy",
    "prepare_form": "Đang mở form",
    "propose_record_calibration": "Đang soạn nhập hiệu chuẩn",
    "propose_judge": "Đang soạn phán định",
    "propose_create_machine": "Đang soạn thêm máy",
    "propose_change_status": "Đang soạn đổi trạng thái",
    "propose_activate": "Đang soạn kích hoạt máy",
    "propose_msa_period": "Đang soạn kỳ MSA",
    "propose_archive": "Đang soạn lưu trữ máy",
    "propose_update_machine": "Đang soạn sửa thông tin máy",
}

_CANCEL: ContextVar[threading.Event | None] = ContextVar("msm_cancel", default=None)


class Cancelled(Exception):
    """Lượt bị người dùng dừng (nút Dừng) — không lưu câu trả lời, không ghi gì."""


def set_cancel(event: threading.Event | None) -> None:
    """Đặt/xoá cờ huỷ cho lượt hiện tại (service gọi trong luồng chạy graph)."""
    _CANCEL.set(event)


def cancelled() -> bool:
    event = _CANCEL.get()
    return event is not None and event.is_set()


def step_label(tool: str, args: dict | None = None) -> str:
    return STEP_LABELS.get(tool, tool)


def emit(event: dict) -> None:
    if event.get("type") in ("llm_wait", "tool_start") and cancelled():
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
