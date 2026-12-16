"""Unit tests cho Tool điều hướng từ xa (navigate_page)."""
from __future__ import annotations

from domain.abnormal.tools.navigation import navigate_page, PAGE_ROUTES


def test_navigate_page_canonical_routes():
    res = navigate_page(target="product_list")
    assert res["nav"]["target"] == "product_list"
    assert res["nav"]["url"] == "/ABNORMAL/AB_PRODUCT_MKHC"
    assert "Danh sách bất thường sản phẩm" in res["message"]

    res_mach = navigate_page(target="machine_list")
    assert res_mach["nav"]["target"] == "machine_list"
    assert res_mach["nav"]["url"] == "/ABNORMAL/AB_MACHINE_MKHC"


def test_navigate_page_form_detail():
    fid = "Q0202-06-20261027-0007"
    res = navigate_page(target="form_detail", form_id=fid)
    assert res["nav"]["target"] == "form_detail"
    assert fid in res["nav"]["url"]
    assert fid in res["message"]
