"""Read-only search over the 5M1E user-guide knowledge base (C12, design rev 2).

The workflow knowledge lives in ``knowledge/fivem1e/*.md`` (copied from the user-guide
PDF). The agent only describes the documented steps; it never performs them.
"""
from __future__ import annotations

from typing import Any

from ..kb_guide import GuideKB
from .registry import tool

NO_HIT_NOTE = "Chưa có thông tin"


@tool(
    name="search_guide",
    description=(
        "Tìm trong tài liệu hướng dẫn sử dụng web 5M1E các bước thao tác: tạo báo cáo mới "
        "(điền vùng màu xanh dương nhạt, đính kèm file), \"Lưu\" giữ bản nháp còn sửa được, "
        "\"Lưu và gửi email\" chốt và không sửa được rồi gửi lên trưởng bộ phận, trưởng bộ phận "
        "duyệt hoặc \"Từ chối\" (báo cáo chuyển \"Bị hủy\"), bộ phận liên quan bổ sung thông tin, "
        "thiết lập địa chỉ gửi mail của các bộ phận liên quan, sửa và xoá báo cáo (chỉ xoá được "
        "trước khi \"Lưu và gửi email\" đến trưởng bộ phận). Gọi tool này khi người dùng hỏi "
        "làm sao, cách hoặc quy trình thao tác trên web; không dùng cho tra cứu dữ liệu báo cáo."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Từ khoá thao tác, ví dụ: gửi báo cáo cho trưởng bộ phận, xoá báo cáo, thiết lập email.",
            },
            "limit": {
                "type": "integer",
                "description": "Số đoạn hướng dẫn tối đa trả về (mặc định 2).",
            },
        },
        "required": ["query"],
    },
)
def search_guide(query: str, kb: GuideKB | None = None, limit: int = 2) -> dict[str, Any]:
    """Top guide chunks for ``query``; ``{hits: [], note}`` when no KB or no match."""
    needle = str(query or "").strip()
    if not needle or kb is None:
        return {"hits": [], "source": "guide", "note": NO_HIT_NOTE}
    hits = kb.search(needle, k=max(1, min(int(limit or 2), 5)))
    out = {
        "hits": [
            {"title": hit["section"], "text": hit["text"], "source": hit["source"]}
            for hit in hits
        ],
        "source": "guide",
    }
    if not out["hits"]:
        out["note"] = NO_HIT_NOTE
    return out
