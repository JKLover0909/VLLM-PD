"""019 Wave C: deep DOM pointing, notifications, menu search intents, tools, filter (stream A)."""
import pytest

from domain.msm.tools import ui

PREFIX = "[Màn hình hiện tại: msm-machine-list]\n"


@pytest.mark.parametrize("text,target", [
    ("nút xuất Excel ở đâu?", "export"),
    ("nút xuất excel ở đâu", "export"),
    ("xuất excel ở đâu", "export"),
    ("nút xuất ở đâu?", "export"),
    ("chỉ cho tôi nút xuất excel", "export"),
    ("chỉ tôi nút xuất", "export"),
    ("chỉ giúp nút xuất excel", "export"),
    ("ngôn ngữ ở đâu?", "language"),
    ("nút đổi ngôn ngữ ở đâu", "language"),
    ("quả địa cầu ở đâu", "language"),
    ("chỉ cho tôi quả địa cầu", "language"),
    ("tô sáng quả địa cầu", "language"),
    ("highlight nút đổi ngôn ngữ", "language"),
    ("hồ sơ ở đâu?", "profile"),
    ("avatar ở đâu", "profile"),
    ("tài khoản ở đâu?", "profile"),
    ("chỉ tôi avatar", "profile"),
    ("chỉ giúp tôi tài khoản", "profile"),
    ("tô sáng avatar", "profile"),
    ("chuông ở đâu?", "notifications"),
    ("chuông thông báo ở đâu?", "notifications"),
    ("thông báo ở đâu", "notifications"),
    ("chỉ cho tôi chuông thông báo", "notifications"),
    ("highlight chuông", "notifications"),
    ("tìm trong menu ở đâu?", "menu_search"),
    ("ô tìm ở đâu?", "menu_search"),
    ("ô tìm kiếm ở đâu?", "menu_search"),
    ("ô tìm trong menu ở đâu", "menu_search"),
    ("chỉ tôi ô tìm trong menu", "menu_search"),
    ("chỉ cho tôi tìm trong menu", "menu_search"),
    ("highlight ô tìm", "menu_search"),
])
def test_point_intent_parsed(text, target):
    assert ui.point_intent(text) == target
    assert ui.point_intent(PREFIX + text) == target


@pytest.mark.parametrize("text", [
    "tìm máy May11",
    "thông tin may11",
    "xuất excel trang này",
    "xuất excel",
    "làm sao xuất excel",
    "cách xuất excel",
    "chỉ tôi cách xuất excel",
    "chỉ tôi may11",
    "tô sáng máy May11",
    "ở đâu bán máy May11",
    "mở thông báo",
    "đổi ngôn ngữ sang tiếng Anh",
    "tìm May11 trong menu",
    "xóa bộ lọc",
])
def test_point_intent_negatives(text):
    assert ui.point_intent(text) is None


@pytest.mark.parametrize("text,op", [
    ("mở thông báo", "open"),
    ("Mở thông báo", "open"),
    ("mở bảng thông báo", "open"),
    ("mở panel thông báo", "open"),
    ("mở chuông", "open"),
    ("mở chuông thông báo", "open"),
    ("đóng thông báo", "close"),
    ("Đóng bảng thông báo", "close"),
    ("đóng panel thông báo", "close"),
    ("đóng chuông", "close"),
    ("đóng chuông thông báo", "close"),
    ("hãy mở thông báo nhé", "open"),
    ("đóng thông báo lại", "close"),
])
def test_notifications_intent_parsed(text, op):
    assert ui.notifications_intent(text) == op
    assert ui.notifications_intent(PREFIX + text) == op


@pytest.mark.parametrize("text", [
    "mở thông báo thế nào?",
    "làm sao mở bảng thông báo",
    "chuông thông báo ở đâu?",
    "thông báo ở đâu",
    "mở menu",
    "thu gọn menu",
    "mở trang chủ",
    "đọc thông báo",
    "xóa thông báo",
])
def test_notifications_intent_negatives(text):
    assert ui.notifications_intent(text) is None


@pytest.mark.parametrize("text,query", [
    ("tìm trong menu thiết bị", "thiết bị"),
    ("Tìm menu máy May11", "máy may11"),
    ("tìm trong menu May11", "may11"),
    ('tìm "kế hoạch" trong menu', "kế hoạch"),
    ("tìm báo cáo trong menu", "báo cáo"),
    ("hãy tìm trong menu hiệu chuẩn nhé", "hiệu chuẩn"),
    ("tìm menu hiệu chuẩn", "hiệu chuẩn"),
])
def test_menu_search_intent_parsed(text, query):
    assert ui.menu_search_intent(text) == query
    assert ui.menu_search_intent(PREFIX + text) == query


@pytest.mark.parametrize("text", [
    "tìm máy May11",
    "Tìm May11",
    "tìm May11 trong trang này",
    "tìm trong trang này",
    "menu ở đâu?",
    "tìm trong menu ở đâu?",
    "tìm trong menu",
    "làm sao tìm trong menu",
])
def test_menu_search_intent_negatives(text):
    assert ui.menu_search_intent(text) is None


def test_point_tool_outputs():
    assert ui.point_element(None, "export")["ui_action"] == {"type": "point", "target": "export"}
    assert ui.point_element(None, "LANGUAGE")["ui_action"] == {"type": "point", "target": "language"}
    assert ui.point_element(None, "notifications")["ui_action"] == {"type": "point", "target": "notifications"}
    assert ui.point_element(None, "profile")["ui_action"] == {"type": "point", "target": "profile"}
    assert ui.point_element(None, "menu_search")["ui_action"] == {"type": "point", "target": "menu_search"}
    assert ui.point_element(None, "invalid")["error"] == "BAD_ARGS"


def test_notifications_tool_outputs():
    assert ui.notifications_panel(None, "open")["ui_action"] == {"type": "notifications", "op": "open"}
    assert ui.notifications_panel(None, "CLOSE")["ui_action"] == {"type": "notifications", "op": "close"}
    assert ui.notifications_panel(None, "mark_all_read")["error"] == "BAD_ARGS"


def test_menu_search_tool_outputs():
    ms = ui.menu_search(None, "kế hoạch")
    assert ms["ui_action"] == {"type": "menu_search", "text": "kế hoạch"}
    assert "tối đa 10" in ms["message"] or "10 mục" in ms["message"]
    for bad in ("", "x" * 101, None):
        assert ui.menu_search(None, bad)["error"] == "BAD_ARGS"


@pytest.mark.parametrize("call,text", [
    ({"tool": "notifications_panel", "ui_action": {"type": "notifications", "op": "open"}}, "mở bảng thông báo"),
    ({"tool": "notifications_panel", "ui_action": {"type": "notifications", "op": "close"}}, "đóng thông báo"),
    ({"tool": "menu_search", "ui_action": {"type": "menu_search", "text": "kế hoạch"}}, "tìm trong menu kế hoạch"),
])
def test_filter_keeps_matching_and_drops_after_free_text_tool(call, text):
    assert ui.filter_ui_action([call], text) is True
    assert ui.filter_ui_action([call, {"tool": "search_docs", "args": {"query": text}}], text) is False
    assert ui.filter_ui_action([call, {"tool": "search_machines"}], text) is False
    assert ui.filter_ui_action([call], "xin chào") is False


def test_filter_drops_value_mismatch():
    call_point = {"tool": "point_element", "ui_action": {"type": "point", "target": "export"}}
    assert ui.filter_ui_action([call_point], "ngôn ngữ ở đâu") is False

    call_noti = {"tool": "notifications_panel", "ui_action": {"type": "notifications", "op": "close"}}
    assert ui.filter_ui_action([call_noti], "mở thông báo") is False

    call_ms = {"tool": "menu_search", "ui_action": {"type": "menu_search", "text": "may12"}}
    assert ui.filter_ui_action([call_ms], "tìm trong menu may11") is False


def test_thong_tin_may_drops_model_called_point_element():
    call = {"tool": "point_element", "ui_action": {"type": "point", "target": "export"}}
    assert ui.filter_ui_action([call], "thông tin may11") is False


def test_point_kept_when_model_also_searched_docs():
    from domain.msm.tools import ui
    calls = [{"tool": "search_docs"}, {"tool": "point_element", "ui_action": {"type": "point", "target": "export"}}]
    assert ui.filter_ui_action(calls, "Nút xuất Excel ở đâu?") is True


def test_point_dropped_when_model_also_called_content_tool():
    from domain.msm.tools import ui
    calls = [{"tool": "search_machines"}, {"tool": "point_element", "ui_action": {"type": "point", "target": "export"}}]
    assert ui.filter_ui_action(calls, "Nút xuất Excel ở đâu?") is False
