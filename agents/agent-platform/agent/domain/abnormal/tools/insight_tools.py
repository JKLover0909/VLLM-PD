"""Các tool thống kê thời gian thực: bản tin tổng hợp và danh sách báo cáo tồn đọng."""
from __future__ import annotations

import datetime as dt
from typing import Any

from ..client import AbnormalClient
from ..insight.digest import build_digest
from ..insight.stuck import parse_date
from .registry import tool

_OPEN_PROGRESS = {"Progress": " <> '100%' "}
_LEVEL_PRIORITY = {"S": 1, "S-1": 1, "A": 2}
_MAX_ROWS = 50


@tool(
    name="get_daily_digest",
    description="Tạo bản tin tổng hợp tình hình sự cố bất thường hôm nay: tổng số báo cáo đang xử lý, "
    "phân bố theo cấp độ và các trường hợp tồn đọng cần ưu tiên. GỌI tool này khi người dùng hỏi "
    "'bản tin sự cố', 'tổng hợp tình hình', 'báo cáo hôm nay' phục vụ giao ban hoặc ca làm việc.",
    parameters={"type": "object", "properties": {}, "required": []},
)
def get_daily_digest(client: AbnormalClient) -> dict[str, Any]:
    """Bản tin tổng hợp sự cố bất thường phục vụ giao ban sáng hoặc chuyển ca."""
    return build_digest(client)


@tool(
    name="get_stuck_reports",
    description="Liệt kê các báo cáo bất thường còn tồn đọng (chưa đạt 100%, bị kẹt trong quy trình) "
    "cả sản phẩm lẫn thiết bị, kèm cấp độ, bước hiện tại, người phụ trách, số ngày mở và mức ưu tiên. "
    "GỌI tool này khi người dùng hỏi về 'báo cáo tồn đọng' hoặc các phiếu 'bị kẹt'.",
    parameters={"type": "object", "properties": {}, "required": []},
)
def get_stuck_reports(client: AbnormalClient) -> dict[str, Any]:
    """Danh sách báo cáo chưa đóng, sắp xếp theo mức ưu tiên và số ngày tồn đọng."""
    items: list[dict[str, Any]] = []
    now = dt.datetime.now()
    for abnormal, category, kind in (
        ("AB_PRODUCT_MKHC", "Q0202-06", "Sản phẩm"),
        ("AB_MACHINE_MKHC", "Q0202-07", "Thiết bị"),
    ):
        try:
            rows = client.list_reports(abnormal=abnormal, condition=dict(_OPEN_PROGRESS), limit=_MAX_ROWS)
        except Exception as exc:  # lỗi MES phải lộ ra cho người dùng, không được nuốt
            return {"error": f"Không lấy được dữ liệu MES ({abnormal}): {exc}"}
        for r in rows:
            if (r.get("Progress") or "").strip() == "100%":
                continue
            created = parse_date(r.get("Create_Date"))
            days_open = (now - created).days if created else 0
            level = (r.get("Abnormal_Level") or "").strip()
            items.append({
                "form_id": r.get("Form_Id") or "",
                "category": category,
                "type": kind,
                "level": level,
                "step": r.get("Current_Step") or "",
                "step_name": r.get("Step_Name") or "",
                "pic": r.get("Full_Name") or "",
                "progress": r.get("Progress") or "0%",
                "days_open": days_open,
                "priority": _LEVEL_PRIORITY.get(level, 3),
            })
    items.sort(key=lambda x: (x["priority"], -x["days_open"]))
    return {"stuck_count": len(items), "stuck_items": items[:20]}
