"""Hàm dựng giao diện và dữ liệu cho trang Chainlit (không phụ thuộc Chainlit runtime)."""
from __future__ import annotations

import json
from typing import Any, Optional

STEP_LABELS = {
    "search_reports": "Tra cứu danh sách báo cáo bất thường",
    "get_report_detail": "Nạp chi tiết dữ liệu 7 bước của form",
    "search_knowledge": "Tra cứu tài liệu nghiệp vụ và quy trình",
    "find_similar_cases": "Tìm kiếm sự cố tương tự trong lịch sử",
    "analyze_root_cause": "Phân tích nguyên nhân gốc rễ (5 Whys)",
    "suggest_countermeasure": "Gợi ý đối sách xử lý và phòng ngừa",
    "get_master_processes": "Tra cứu danh mục công đoạn sản xuất",
    "get_master_machines": "Tra cứu danh mục máy móc thiết bị",
}


def step_label(tool_name: str) -> str:
    return STEP_LABELS.get(tool_name, f"Thực thi {tool_name}")


def steps_from_tool_calls(tool_calls: Optional[list[dict[str, Any]]]) -> list[dict[str, str]]:
    """Chuyển đổi danh sách tool_calls thành các bước hiển thị giao diện tiếng Việt."""
    out = []
    for call in tool_calls or []:
        tool = str(call.get("tool") or "")
        args = call.get("args") or {}
        try:
            rendered = json.dumps(args, ensure_ascii=False)
            if len(rendered) > 150:
                rendered = rendered[:149] + "…"
        except Exception:
            rendered = str(args)[:150]

        out.append({
            "name": step_label(tool),
            "args": rendered,
            "error": call.get("error"),
        })
    return out


def starters() -> list[tuple[str, str]]:
    """Danh sách các câu hỏi gợi ý ban đầu cho người dùng."""
    return [
        ("Bản tin sự cố hôm nay", "/bantin"),
        ("Báo cáo tồn đọng cần duyệt", "Những báo cáo bất thường nào đang bị tồn đọng quá hạn chưa duyệt?"),
        ("Hướng dẫn tạo mới báo cáo", "Làm thế nào để tạo mới một báo cáo sản phẩm bất thường trên web?"),
        ("Quy trình 7 bước B1-B7", "Giải thích trách nhiệm của MA, PE, QA trong quy trình 7 bước xử lý bất thường."),
        ("Cấp độ lỗi và phân quyền", "Tiêu chuẩn phân loại cấp độ lỗi S, S-1, A, B và cấp bậc phê duyệt tương ứng."),
        ("Tra cứu 64 công đoạn", "Danh mục mã viết tắt của các công đoạn sản xuất trong nhà máy gồm những gì?"),
    ]
