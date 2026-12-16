"""Mô hình dữ liệu và hàm tiện ích domain cho Abnormal System."""
from __future__ import annotations

from typing import Any
from urllib.parse import quote
from pydantic import BaseModel, ConfigDict, Field

from . import config


class ReportSummary(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    form_id: str = Field(alias="Form_Id")
    lot_id: str | None = Field(default=None, alias="Lot_Id")
    product_id: str | None = Field(default=None, alias="Product_Id")
    abnormal_level: str | None = Field(default=None, alias="Abnormal_Level")
    occur_department: str | None = Field(default=None, alias="Occur_Department")
    abnormal_finder: str | None = Field(default=None, alias="Abnormal_Finder")
    abnormal_phenomena: str | None = Field(default=None, alias="Abnormal_Phenomena")
    progress: str | None = Field(default=None, alias="Progress")
    status: str | None = Field(default=None, alias="Status")
    step_name: str | None = Field(default=None, alias="Step_Name")
    full_name: str | None = Field(default=None, alias="Full_Name")
    found_date: str | None = Field(default=None, alias="Found_Date")


def category_for(form_id: str) -> tuple[str, str]:
    """Suy ra (category, abnormal) từ mã phiếu; mặc định Q0202-06 / AB_PRODUCT_MKHC."""
    fid = str(form_id or "").strip()
    if fid.startswith("Q0202-07"):
        return ("Q0202-07", "AB_MACHINE_MKHC")
    return ("Q0202-06", "AB_PRODUCT_MKHC")


def make_direct_url(form_id: str, category: str | None = None) -> str:
    """Tạo link mở trực tiếp báo cáo trên Web UI Apache/PHP."""
    if category is None:
        category = category_for(form_id)[1]
    return f"{config.MES_WEB_URL}/ABNORMAL/{category}?formid={quote(form_id, safe='-_')}"


def parse_step_data(decoded_form_data: dict[str, Any]) -> dict[str, Any]:
    """Trích xuất và tóm tắt thông tin quan trọng qua các bước P1..P7 từ Form_Data giải mã."""
    b1_info = {
        "form_id": decoded_form_data.get("P1_M_A_004"),
        "occur_department": decoded_form_data.get("P1_M_M_006"),
        "found_time": decoded_form_data.get("P1_M_M_008"),
        "product_id": decoded_form_data.get("P1_M_A_010"),
        "lot_id": decoded_form_data.get("P1_M_M_011"),
        "abnormal_phenomena": decoded_form_data.get("P1_M_M_020") or decoded_form_data.get("P1_M_M_022"),
        "defect_rate": decoded_form_data.get("P1_M_M_016"),
        "checked_qty": decoded_form_data.get("P1_M_M_012"),
        "ng_qty": decoded_form_data.get("P1_M_M_013"),
        "reporter": decoded_form_data.get("P1_M_A_038"),
    }
    return {
        "b1_registration": {k: v for k, v in b1_info.items() if v is not None},
        "raw_fields_count": len(decoded_form_data),
    }
