"""020 Wave D: logout and mark-all-read intents, tools, filter (stream A)."""
import pytest

from domain.msm.tools import ui

PREFIX = "[Màn hình hiện tại: msm-machine-list]\n"


@pytest.mark.parametrize("text", [
    "đăng xuất",
    "Đăng xuất",
    "thoát",
    "logout",
    "log out",
    "sign out",
    "đăng xuất khỏi website",
    "đăng xuất khỏi hệ thống",
    "đăng xuất khỏi tài khoản",
    "đăng xuất khỏi trang web",
    "đăng xuất khỏi msm",
    "đăng xuất website",
    "đăng xuất hệ thống",
    "đăng xuất tài khoản",
    "đăng xuất trang web",
    "đăng xuất msm",
    "thoát khỏi website",
    "thoát hệ thống",
    "cho tôi đăng xuất",
    "hãy đăng xuất",
    "giúp tôi đăng xuất",
    "đăng xuất giúp tôi",
    "đăng xuất giùm tôi",
    "đăng xuất giúp",
    "đăng xuất giùm",
    "cho tôi thoát",
    "hãy thoát",
    "giúp tôi thoát giùm tôi",
    "hãy đăng xuất khỏi website nhé",
    "đăng xuất đi",
    "đăng xuất nha",
])
def test_logout_intent_parsed(text):
    assert ui.logout_intent(text) == "logout"
    assert ui.logout_intent(PREFIX + text) == "logout"


@pytest.mark.parametrize("text", [
    "làm sao đăng xuất?",
    "đăng xuất ở đâu",
    "thông tin máy May11",
    "đăng xuất máy May11",
    "đăng xuất khi nào",
    "thoát máy May11",
    "hướng dẫn đăng xuất",
    "đăng xuất thế nào",
    "đăng xuất được không",
    "đăng xuất là gì",
    "đăng xuất?",
    "cách đăng xuất",
    "làm sao để đăng xuất",
    "đăng xuất ở đâu?",
])
def test_logout_intent_negatives(text):
    assert ui.logout_intent(text) is None


@pytest.mark.parametrize("text", [
    "đánh dấu tất cả thông báo là đã đọc",
    "Đánh dấu tất cả thông báo là đã đọc",
    "đánh dấu hết thông báo là đã đọc",
    "đặt toàn bộ thông báo thành đã đọc",
    "đánh dấu thông báo đã đọc",
    "đánh dấu đã đọc",
    "đánh dấu tất cả là đã đọc",
    "đặt thông báo thành đã đọc",
    "đánh dấu đã đọc hết",
    "đánh dấu đã đọc tất cả",
    "đọc hết thông báo",
    "Đọc hết thông báo",
    "mark all read",
    "mark all notifications read",
    "mark all as read",
    "mark all notifications as read",
    "hãy đánh dấu tất cả thông báo là đã đọc giúp tôi",
    "đọc hết thông báo nhé",
])
def test_mark_read_intent_parsed(text):
    assert ui.mark_read_intent(text) == "mark_all_read"
    assert ui.mark_read_intent(PREFIX + text) == "mark_all_read"


@pytest.mark.parametrize("text", [
    "đánh dấu máy May11 đã đọc",
    "làm sao đánh dấu thông báo đã đọc?",
    "đánh dấu đã đọc ở đâu",
    "đọc thông báo",
    "thông báo ở đâu",
    "mở thông báo",
    "đóng thông báo",
    "thông tin máy May11",
    "đánh dấu thông báo thế nào",
    "cách đánh dấu đã đọc",
    "đọc hết thông báo được không?",
    "đánh dấu đã đọc là gì",
])
def test_mark_read_intent_negatives(text):
    assert ui.mark_read_intent(text) is None


def test_logout_tool_outputs():
    out = ui.logout_site(None)
    assert out["ui_action"] == {"type": "logout"}
    assert "Xác nhận" in out["message"]
    assert out["message"].startswith("Đang")


def test_mark_read_tool_outputs():
    out = ui.mark_notifications_read(None)
    assert out["ui_action"] == {"type": "mark_all_read"}
    assert "Xác nhận" in out["message"]
    assert out["message"].startswith("Đang")


@pytest.mark.parametrize("call,text", [
    ({"tool": "logout_site", "ui_action": {"type": "logout"}}, "đăng xuất"),
    ({"tool": "logout_site", "ui_action": {"type": "logout"}}, "thoát khỏi hệ thống"),
    ({"tool": "mark_notifications_read", "ui_action": {"type": "mark_all_read"}}, "đánh dấu tất cả thông báo là đã đọc"),
    ({"tool": "mark_notifications_read", "ui_action": {"type": "mark_all_read"}}, "đọc hết thông báo"),
])
def test_filter_keeps_matching_logout_and_mark_read(call, text):
    assert ui.filter_ui_action([call], text) is True


def test_filter_drops_model_called_logout_site_without_matching_intent():
    call = {"tool": "logout_site", "ui_action": {"type": "logout"}}
    assert ui.filter_ui_action([call], "thông tin máy May11") is False
    assert ui.filter_ui_action([call], "đăng xuất máy May11") is False
    assert ui.filter_ui_action([call], "làm sao đăng xuất?") is False
    assert ui.filter_ui_action([call], "đăng xuất ở đâu") is False


def test_filter_drops_model_called_mark_read_without_matching_intent():
    call = {"tool": "mark_notifications_read", "ui_action": {"type": "mark_all_read"}}
    assert ui.filter_ui_action([call], "đánh dấu máy May11 đã đọc") is False
    assert ui.filter_ui_action([call], "thông tin máy May11") is False
    assert ui.filter_ui_action([call], "làm sao đánh dấu thông báo đã đọc?") is False


def test_logout_site_dropped_after_content_tool():
    calls = [{"tool": "search_machines"}, {"tool": "logout_site", "ui_action": {"type": "logout"}}]
    assert ui.filter_ui_action(calls, "đăng xuất") is False


def test_mark_notifications_read_dropped_after_content_tool():
    calls = [{"tool": "search_machines"}, {"tool": "mark_notifications_read", "ui_action": {"type": "mark_all_read"}}]
    assert ui.filter_ui_action(calls, "đọc hết thông báo") is False


def test_logout_site_dropped_after_model_search_docs():
    calls = [{"tool": "search_docs", "args": {"query": "đăng xuất"}}, {"tool": "logout_site", "ui_action": {"type": "logout"}}]
    assert ui.filter_ui_action(calls, "đăng xuất") is False
