import pytest
from domain.msm.tools.selection import select_tools


def test_select_tools_carried_intent_keeps_write_tools():
    out = select_tools("nhầm, là máy May11", carried_intent="đổi tên máy X thành Y")
    assert "propose_update_machine" in out


def test_select_tools_dat_nguoi_phu_trach_selects_propose_update_machine():
    out = select_tools("đặt người phụ trách máy Test1 là admin", linked=["Test1"])
    assert "propose_update_machine" in out


def test_select_tools_dat_nguoi_phu_trach_unknown_user():
    out = select_tools("đặt người phụ trách máy Test1 là nguoi-khong-ton-tai", linked=["Test1"])
    assert "propose_update_machine" in out


def test_select_tools_read_coref_includes_get_machine_detail():
    out = select_tools("2 máy đấy ai quản lý", targets=["May3", "May11"])
    assert "get_machine_detail" in out
