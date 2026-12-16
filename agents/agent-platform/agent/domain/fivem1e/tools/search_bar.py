"""Search the user's report rows by one named search-bar field (C11, design rev 2).

The 9 fields come from the web's own search bar (``SEARCH_BAR_FIND_OPTION``). Filtering runs
locally on the already-loaded rows — the ``Where`` SQL fragment is never touched (injection
surface), and no catalog data mixes in (design R3).
"""
from __future__ import annotations

from typing import Any

from .. import reports, views
from ..client import Fivem1eClient
from ..reports import fold
from .lookup import _load, _with_view
from .registry import tool

# The 9 E4 search-bar fields; ``search_options()`` documents the same set on the web.
SEARCH_FIELDS = (
    "Manage_Code",
    "Changes",
    "Reason",
    "Department",
    "Change_Type",
    "Applicable_Product_Code",
    "Maker",
    "Report_Rank",
    "Lot_Id",
)


@tool(
    name="search_by_field",
    description=(
        "Tìm báo cáo 5M1E theo một trường cụ thể của thanh tìm kiếm web: Manage_Code (mã quản lý), "
        "Changes (nội dung thay đổi), Reason (lý do), Department (mã/tên công đoạn), Change_Type "
        "(loại thay đổi), Applicable_Product_Code (mã sản phẩm áp dụng), Maker, Report_Rank (hạng), "
        "Lot_Id (số lot). Lọc trên dữ liệu người dùng được xem, không phân biệt hoa thường và dấu. "
        "Dùng khi người dùng nêu rõ tên trường, ví dụ 'báo cáo có Lot_Id L2311'."
    ),
    parameters={
        "type": "object",
        "properties": {
            "field": {
                "type": "string",
                "description": "Tên trường: Manage_Code, Changes, Reason, Department, Change_Type, "
                               "Applicable_Product_Code, Maker, Report_Rank hoặc Lot_Id.",
            },
            "value": {
                "type": "string",
                "description": "Giá trị cần tìm (khớp một phần, không dấu).",
            },
            "limit": {
                "type": "integer",
                "description": "Số báo cáo tối đa trả về (mặc định 10).",
            },
        },
        "required": ["field", "value"],
    },
    hidden=True,
)
def search_by_field(
    client: Fivem1eClient,
    field: str,
    value: str,
    limit: int = 10,
) -> dict[str, Any]:
    name = next((f for f in SEARCH_FIELDS if fold(f) == fold(field)), None)
    if name is None:
        return {"error": "unknown_field", "allowed": list(SEARCH_FIELDS)}
    needle = fold(value)
    if not needle:
        return {
            "matched": 0,
            "returned": 0,
            "truncated": False,
            "reports": [],
            "note": "Thiếu giá trị cần tìm cho trường " + name,
        }
    rows, truncated = _load(client)
    matched = [row for row in rows if needle in fold(row.get(name))]
    shown = matched[: max(1, int(limit or 10))]
    return _with_view({
        "matched": len(matched),
        "returned": len(shown),
        "truncated": truncated,
        "reports": [reports.summarize(row) for row in shown],
    }, views.SEARCH_TITLE, matched, truncated)
