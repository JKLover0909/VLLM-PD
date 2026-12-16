"""Tool tra cứu tri thức nghiệp vụ hệ thống bất thường từ knowledge/*.md."""
from __future__ import annotations

from typing import Any
from ..kb import KB, relevant
from .registry import tool

NO_DOCS_MESSAGE = "Tài liệu hệ thống không có thông tin về nội dung này."


@tool(
    name="search_knowledge",
    description="Tra cứu hướng dẫn nghiệp vụ, thao tác trên giao diện, quy trình 7 bước, cấp độ lỗi (S, S-1, A, B-1, B-2) và thẩm quyền phê duyệt từ bộ tài liệu chuẩn của nhà máy. KHÔNG dùng để tra cứu số liệu cụ thể của báo cáo hay danh sách báo cáo.",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Câu hỏi hoặc từ khóa cần tra cứu (ví dụ: cách tạo mới báo cáo, quy trình bước 3, phân quyền cấp S, công đoạn AOI)"},
            "limit": {"type": "integer", "description": "Số lượng đoạn văn bản trả về (mặc định: 2)"},
        },
        "required": ["query"],
    },
)
def search_knowledge(kb: KB, query: str, limit: int = 2) -> dict[str, Any]:
    hits = kb.search(query=query, k=5)
    kept = [h for h in hits if relevant(h, query)]
    if not kept:
        return {"found": False, "chunks": [], "message": NO_DOCS_MESSAGE}

    return {
        "found": True,
        "count": len(kept[:limit]),
        "results": [
            {
                "section": h["section"],
                "content": h["text"],
                "source": h["source"],
            }
            for h in kept[:limit]
        ],
    }
