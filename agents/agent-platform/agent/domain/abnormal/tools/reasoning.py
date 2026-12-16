"""Công cụ suy luận nguyên nhân gốc rễ và tra cứu các case bất thường tương tự đã đóng."""
from __future__ import annotations

from typing import Any
from ..client import AbnormalClient
from ..labels import level_label, status_label, step_label
from ..models import make_direct_url
from .registry import tool


@tool(
    name="find_similar_cases",
    description="Tìm kiếm các case bất thường tương tự đã được xử lý thành công trong quá khứ (tiến độ 100% hoặc có đối sách) để tham khảo nguyên nhân gốc và đối sách đã áp dụng.",
    parameters={
        "type": "object",
        "properties": {
            "phenomena": {"type": "string", "description": "Hiện tượng lỗi cần tìm case tương tự (ví dụ: unfill lỗ dài, lệch lỗ khoan, phồng rộp, ngắn mạch)"},
            "occur_department": {"type": "string", "description": "Công đoạn phát sinh (ví dụ: AOI, Laser Drilling)"},
            "limit": {"type": "integer", "description": "Số lượng case tương tự tối đa cần tìm (mặc định: 3)"},
        },
        "required": [],
    }
)
def find_similar_cases(
    client: AbnormalClient,
    phenomena: str = "",
    occur_department: str = "",
    limit: int = 3,
) -> dict[str, Any]:
    cond: dict[str, Any] = {
        "Progress": " = '100%' ",
        "Limit": 20,
    }
    closed_reports = client.list_reports(abnormal="AB_PRODUCT_MKHC", condition=cond, limit=20)
    if not closed_reports:
        closed_reports = client.list_reports(abnormal="AB_PRODUCT_MKHC", condition={"Progress": " LIKE '%%' "}, limit=20)

    p_kw = (phenomena or "").lower().strip()
    d_kw = (occur_department or "").lower().strip()

    scored = []
    for r in closed_reports:
        r_pheno = str(r.get("Abnormal_Phenomena") or "").lower()
        r_dept = str(r.get("Occur_Department") or "").lower()

        score = 0
        if p_kw and (p_kw in r_pheno or r_pheno in p_kw):
            score += 3
        if d_kw and (d_kw in r_dept or r_dept in d_kw):
            score += 2
        if r.get("Progress") == "100%":
            score += 1

        scored.append((score, r))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_matches = [item[1] for item in scored[:limit]]

    return {
        "count": len(top_matches),
        "cases": [
            {
                "form_id": r.get("Form_Id"),
                "product_id": r.get("Product_Id"),
                "lot_id": r.get("Lot_Id"),
                "abnormal_level": level_label(r.get("Abnormal_Level")),
                "status": status_label(r.get("Status")),
                "occur_department": r.get("Occur_Department"),
                "abnormal_phenomena": r.get("Abnormal_Phenomena"),
                "progress": r.get("Progress"),
                "step_name": step_label(r.get("Step_Name")),
                "direct_url": make_direct_url(r.get("Form_Id", "")),
            }
            for r in top_matches
        ],
    }


@tool(
    name="suggest_5whys_and_countermeasures",
    description="Gợi ý khung phân tích 5 Whys (5 Tại sao), phân tích 4M1E và cấu trúc đối sách tạm thời & lâu dài cho kỹ sư PE và QA theo tiêu chuẩn MKAC.",
    parameters={
        "type": "object",
        "properties": {
            "abnormal_phenomena": {"type": "string", "description": "Mô tả hiện tượng lỗi (ví dụ: Lệch lỗ khoan NC, Unfilled mạ, Bọt khí SR)"},
            "occur_department": {"type": "string", "description": "Công đoạn xảy ra lỗi"},
        },
        "required": ["abnormal_phenomena"],
    }
)
def suggest_5whys_and_countermeasures(
    abnormal_phenomena: str,
    occur_department: str = "",
) -> dict[str, Any]:
    return {
        "framework": "5 Whys & 4M1E Root Cause Analysis",
        "phenomena": abnormal_phenomena,
        "department": occur_department or "Tất cả công đoạn",
        "analysis_guideline": {
            "step_1_occurrence_cause": "Phân tích nguyên nhân phát sinh tại công đoạn (Do Man: thao tác, Machine: sai lệch thông số/đồ gá, Material: vật liệu lỗi, Method: sai quy trình).",
            "step_2_escape_cause": "Phân tích nguyên nhân lọt lưới (Tại sao công đoạn kiểm soát trước đó không chặn được lỗi).",
            "step_3_containment_action": "Đối sách tạm thời: Dừng chuyền, khoanh vùng 3 khu vực (WIP, Kho, Đã xuất), kiểm tra 100% các lô nghi ngờ.",
            "step_4_permanent_action": "Đối sách lâu dài: Khóa thông số trên máy/MES, cải tiến đồ gá, cập nhật tài liệu SOP và FMEA.",
        },
    }
