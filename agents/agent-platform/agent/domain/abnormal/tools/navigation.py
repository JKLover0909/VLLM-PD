"""Tool điều hướng từ xa giữa các màn hình hệ thống bất thường MES."""
from __future__ import annotations

import re
from typing import Any, Optional
from ..domain import make_direct_url
from .registry import tool

PAGE_ROUTES = {
    "product_list": ("/ABNORMAL/AB_PRODUCT_MKHC", "Danh sách bất thường sản phẩm"),
    "machine_list": ("/ABNORMAL/AB_MACHINE_MKHC", "Danh sách bất thường thiết bị"),
}

FORM_ID_RE = re.compile(r"Q0202-(?:06|07)-\d{8}-\d{4}")


@tool(
    name="navigate_page",
    description="Chuyển màn hình web MES sang màn hình nghiệp vụ ('product_list', 'machine_list') hoặc mở trực tiếp một mã phiếu bất thường ('form_detail'). Dùng khi người dùng bảo 'mở', 'vào', 'chuyển sang' một trang hoặc xem chi tiết một phiếu.",
    parameters={
        "type": "object",
        "properties": {
            "target": {"type": "string", "description": "Màn hình đích: 'product_list', 'machine_list', hoặc 'form_detail'"},
            "form_id": {"type": "string", "description": "Mã phiếu bất thường cần mở (ví dụ: Q0202-06-20261027-0007)"},
        },
        "required": ["target"],
    },
)
def navigate_page(target: str, form_id: Optional[str] = None) -> dict[str, Any]:
    target = (target or "").strip().lower()
    if form_id or target == "form_detail":
        fid = (form_id or "").strip()
        url = make_direct_url(fid) if fid else "/ABNORMAL/AB_PRODUCT_MKHC"
        title = f"Chi tiết phiếu {fid}" if fid else "Chi tiết phiếu bất thường"
        return {
            "nav": {"url": url, "title": title, "target": "form_detail", "form_id": fid},
            "message": f"Đang chuyển đến màn hình {title}...",
        }
    canonical_target = target if target in PAGE_ROUTES else "product_list"
    url, title = PAGE_ROUTES[canonical_target]
    return {
        "nav": {"url": url, "title": title, "target": canonical_target},
        "message": f"Đang chuyển đến màn hình {title}...",
    }
