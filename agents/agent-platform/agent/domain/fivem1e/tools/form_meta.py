"""Explain what a 5M1E form field means (C13, design rev 2).

Label/type/allowed values come from ``POST /core/htmlForm?Form_Id=QMS_5M1E`` (cached per
client) with the ``/languagelogin`` Vi column as label fallback. Read-only metadata; the raw
SQL some select options carry never reaches the answer (design R6).
"""
from __future__ import annotations

from typing import Any

from ..client import Fivem1eClient
from ..reports import fold
from .guide import NO_HIT_NOTE
from .registry import tool


@tool(
    name="explain_field",
    description=(
        "Giải nghĩa một trường trên form 5M1E (form QMS_5M1E): nhãn tiếng Việt, kiểu dữ liệu và "
        "các giá trị chọn được khi là trường chọn. Dùng khi người dùng hỏi một trường là gì, ví dụ "
        "'Report_Rank nghĩa là gì', 'Approve_Changes_2 là gì'. Không đọc giá trị của báo cáo."
    ),
    parameters={
        "type": "object",
        "properties": {
            "field": {
                "type": "string",
                "description": "Tên trường trên form, ví dụ Report_Rank, Approve_Changes_2.",
            },
        },
        "required": ["field"],
    },
    hidden=True,
)
def explain_field(client: Fivem1eClient, field: str) -> dict[str, Any]:
    needle = fold(field)
    if not needle:
        return {"note": NO_HIT_NOTE}
    for row in client.form_meta():
        if fold(row.get("field")) != needle:
            continue
        label = str(row.get("label") or "")
        if not label:
            label = client.i18n().get(str(row.get("field") or ""), "")
        return {
            "field": row.get("field"),
            "label": label,
            "type": row.get("type") or "",
            "options": row.get("options") or [],
            "source": "web_form",
        }
    return {"note": NO_HIT_NOTE}
