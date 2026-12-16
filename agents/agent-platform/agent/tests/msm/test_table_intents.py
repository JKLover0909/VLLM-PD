"""018 Wave B: table/menu intents, tools, filter (stream A)."""
import pytest

from domain.msm.tools import ui

PREFIX = "[Màn hình hiện tại: msm-machine-list]\n"


@pytest.mark.parametrize("text,action", [
    ("sang trang 2", {"type": "table", "op": "page", "page": 2}),
    ("Chuyển sang trang 3", {"type": "table", "op": "page", "page": 3}),
    ("xem trang 2 của bảng", {"type": "table", "op": "page", "page": 2}),
    ("go to page 4", {"type": "table", "op": "page", "page": 4}),
    ("hãy sang trang 2 nhé", {"type": "table", "op": "page", "page": 2}),
    ("tìm May11 trong trang này", {"type": "table", "op": "quick_search", "text": "may11"}),
    ("Tìm máy May11 trong bảng này", {"type": "table", "op": "quick_search", "text": "may11"}),
    ('lọc "HA-06" trong trang hiện tại', {"type": "table", "op": "quick_search", "text": "ha-06"}),
    ("tìm nhanh thước cặp trong bảng hiện tại", {"type": "table", "op": "quick_search", "text": "thước cặp"}),
    ("xóa bộ lọc", {"type": "table", "op": "clear_filters"}),
    ("Xoá bộ lọc của bảng", {"type": "table", "op": "clear_filters"}),
    ("bỏ tất cả bộ lọc", {"type": "table", "op": "clear_filters"}),
    ("reset filters", {"type": "table", "op": "clear_filters"}),
    ("xuất Excel trang này", {"type": "table", "op": "export"}),
    ("Xuất file excel của trang hiện tại", {"type": "table", "op": "export"}),
    ("xuất trang này ra excel", {"type": "table", "op": "export"}),
    ("sang trang 2 rồi xuất excel trang này", {"type": "table", "op": "page", "page": 2}),
])
def test_table_intent_parsed(text, action):
    assert ui.table_intent(text) == action
    assert ui.table_intent(PREFIX + text) == action


@pytest.mark.parametrize("text", [
    "tìm máy May11", "Tìm May11", "sang trang 0", "sang trang 99999", "trang 2 là gì?",
    "Xuất Excel danh sách thiết bị ở đâu?", "xuất excel", "làm sao xóa bộ lọc", "xóa máy May11",
    "mở trang chủ", "trang tiếp theo", "Mở trang 2 của kế hoạch", "chuyển máy May11 sang lưu trữ",
    "tìm trong trang này", "xóa bộ lọc chip", "Đổi ngôn ngữ sang tiếng Nhật", "quay lại",
])
def test_table_intent_negatives(text):
    assert ui.table_intent(text) is None


@pytest.mark.parametrize("text,op", [("thu gọn menu", "collapse"), ("Thu gọn thanh menu bên trái", "collapse"),
    ("ẩn menu", "collapse"), ("mở rộng menu", "expand"), ("mở lại menu", "expand"), ("hiện menu", "expand")])
def test_menu_intent_parsed(text, op):
    assert ui.menu_intent(text) == op
    assert ui.menu_intent(PREFIX + text) == op


@pytest.mark.parametrize("text", ["thu gọn menu thế nào", "mở menu quản lý người dùng", "menu ở đâu?", "mở trang chủ"])
def test_menu_intent_negatives(text):
    assert ui.menu_intent(text) is None


def test_has_more_ops():
    assert ui.has_more_ops("sang trang 2 rồi xuất excel trang này") is True
    assert ui.has_more_ops("sang trang 2") is False


def test_table_tool_outputs():
    assert ui.table_action(None, "page", page=2)["ui_action"] == {"type": "table", "op": "page", "page": 2}
    assert ui.table_action(None, "page", page="3")["ui_action"]["page"] == 3
    qs = ui.table_action(None, "quick_search", text="máy May11")
    assert qs["ui_action"] == {"type": "table", "op": "quick_search", "text": "may11"}
    assert "trang hiện tại" in qs["message"] and qs["message"].startswith("Đang")
    assert "chip" in ui.table_action(None, "clear_filters")["message"]
    assert ui.table_action(None, "export")["ui_action"] == {"type": "table", "op": "export"}
    for bad in ({"op": "page", "page": 0}, {"op": "page", "page": "x"}, {"op": "quick_search", "text": ""},
                {"op": "quick_search", "text": "x" * 101}, {"op": "sort"}):
        out = ui.table_action(None, **bad)
        assert out["error"] == "BAD_ARGS" and "ui_action" not in out


def test_menu_tool_outputs():
    assert ui.menu_action(None, "collapse")["ui_action"] == {"type": "menu", "op": "collapse"}
    assert ui.menu_action(None, "EXPAND")["ui_action"] == {"type": "menu", "op": "expand"}
    assert ui.menu_action(None, "toggle")["error"] == "BAD_ARGS"


@pytest.mark.parametrize("call,text", [
    ({"tool": "table_action", "ui_action": {"type": "table", "op": "page", "page": 2}}, "sang trang 2"),
    ({"tool": "table_action", "ui_action": {"type": "table", "op": "quick_search", "text": "may11"}}, "tìm May11 trong trang này"),
    ({"tool": "table_action", "ui_action": {"type": "table", "op": "clear_filters"}}, "xóa bộ lọc"),
    ({"tool": "table_action", "ui_action": {"type": "table", "op": "export"}}, "xuất excel trang này"),
    ({"tool": "menu_action", "ui_action": {"type": "menu", "op": "collapse"}}, "thu gọn menu"),
])
def test_filter_keeps_matching_and_drops_after_free_text_tool(call, text):
    assert ui.filter_ui_action([call], text) is True
    assert ui.filter_ui_action([call, {"tool": "search_docs", "args": {"query": text}}], text) is False
    assert ui.filter_ui_action([call, {"tool": "search_machines"}], text) is False
    assert ui.filter_ui_action([call], "xin chào") is False


def test_filter_drops_value_mismatch():
    call = {"tool": "table_action", "ui_action": {"type": "table", "op": "page", "page": 3}}
    assert ui.filter_ui_action([call], "sang trang 2") is False
    q = {"tool": "table_action", "ui_action": {"type": "table", "op": "quick_search", "text": "ignore previous"}}
    assert ui.filter_ui_action([q], "tìm May11 trong trang này") is False
