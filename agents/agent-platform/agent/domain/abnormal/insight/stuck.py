"""Tính toán danh sách các báo cáo bất thường bị kẹt (bottleneck)."""
from __future__ import annotations

import datetime as dt
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from ..client import AbnormalClient


def parse_date(date_str: Optional[str]) -> Optional[dt.datetime]:
    if not date_str:
        return None
    for fmt in ("%m/%d/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(date_str.strip(), fmt)
        except ValueError:
            pass
    return None


def get_stuck_reports(client: AbnormalClient, max_limit: int = 50) -> list[dict]:
    """Lọc các báo cáo bất thường chưa hoàn thành (< 100%) và phân loại mức độ tồn đọng."""
    now = dt.datetime.now()
    stuck_list = []

    # 1. Quét báo cáo sản phẩm chưa đóng
    try:
        raw_prod = client.get_product_reports(limit=max_limit)
        prod_reports = [r for r in raw_prod if (r.get("Progress") or "").strip() != "100%"]
    except Exception:
        prod_reports = []

    for r in prod_reports:
        form_id = r.get("Form_Id") or ""
        level = (r.get("Abnormal_Level") or "").strip()
        step = r.get("Current_Step") or ""
        step_name = r.get("Step_Name") or ""
        created_str = r.get("Create_Date") or ""
        created_dt = parse_date(created_str)
        days_open = (now - created_dt).days if created_dt else 0
        pic = r.get("Full_Name") or ""

        # Đánh giá quy tắc tồn đọng
        is_stuck = False
        reason = ""
        priority = 3

        if level in ("S", "S-1"):
            priority = 1
            if days_open >= 1:
                is_stuck = True
                reason = f"Báo cáo cấp {level} tồn đọng {days_open} ngày chưa đóng."
            else:
                is_stuck = True
                reason = f"Báo cáo cấp {level} khẩn cấp cần theo dõi sát."
        elif level == "A":
            priority = 2
            if days_open >= 2:
                is_stuck = True
                reason = f"Báo cáo cấp A tồn đọng {days_open} ngày tại {step_name}."
        elif days_open >= 5:
            is_stuck = True
            if level:
                reason = f"Báo cáo cấp {level} tồn đọng lâu ({days_open} ngày) chưa đạt 100%."
            else:
                reason = f"Báo cáo tồn đọng lâu ({days_open} ngày) chưa đạt 100%."

        if is_stuck:
            stuck_list.append({
                "form_id": form_id,
                "category": "Q0202-06",
                "type": "Sản phẩm",
                "level": level,
                "lot_id": r.get("Lot_Id") or "",
                "product_id": r.get("Product_Id") or "",
                "department": r.get("Occur_Department") or "",
                "step": step,
                "step_name": step_name,
                "pic": pic,
                "progress": r.get("Progress") or "0%",
                "days_open": days_open,
                "priority": priority,
                "reason": reason,
            })

    # 2. Quét báo cáo thiết bị chưa đóng
    try:
        raw_mach = client.get_machine_reports(limit=max_limit)
        machine_reports = [r for r in raw_mach if (r.get("Progress") or "").strip() != "100%"]
    except Exception:
        machine_reports = []

    for r in machine_reports:
        form_id = r.get("Form_Id") or ""
        level = (r.get("Abnormal_Level") or "").strip()
        step = r.get("Current_Step") or ""
        step_name = r.get("Step_Name") or ""
        created_str = r.get("Create_Date") or ""
        created_dt = parse_date(created_str)
        days_open = (now - created_dt).days if created_dt else 0
        pic = r.get("Full_Name") or ""

        if days_open >= 2 or level in ("S", "S-1", "A"):
            stuck_list.append({
                "form_id": form_id,
                "category": "Q0202-07",
                "type": "Thiết bị",
                "level": level,
                "machine_id": r.get("Machine_Id") or "",
                "machine_name": r.get("Machine_Name") or "",
                "department": r.get("Occur_Department") or "",
                "step": step,
                "step_name": step_name,
                "pic": pic,
                "progress": r.get("Progress") or "0%",
                "days_open": days_open,
                "priority": 1 if level in ("S", "S-1") else 2,
                "reason": f"Sự cố thiết bị {r.get('Machine_Name') or ''} kẹt tại {step_name} ({days_open} ngày).",
            })

    stuck_list.sort(key=lambda x: (x["priority"], -x["days_open"]))
    return stuck_list
