"""020 Wave D: logout and mark-all-read ui_action through graph and service (stream A)."""
import pytest

from conftest import MID, MID2, _tables
from fakes import FakeClient
from test_service import _answer, _service, _tool
from test_ui_intents import GraphSession

from domain.msm import config, guards, toolbox
from domain.msm.tools import registry, selection, ui


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")


@pytest.fixture(autouse=True)
def _audit(monkeypatch):
    monkeypatch.setattr(toolbox, "audit", lambda *a, **k: None)


def _ask(tmp_path, text, script=None, **kw):
    svc = _service(tmp_path, script or [_answer("Đang thực hiện."), _answer("Đang thực hiện.")])
    return svc.ask(FakeClient(_tables(), username="admin"), "admin:t", text, **kw)


def test_logout_graph_returns_ui_action(tmp_path):
    out = _ask(tmp_path, "đăng xuất", page="msm-machine-list")
    assert out["ui_action"] == {"type": "logout"}
    assert out["nav"] is None
    assert out["pending_ids"] == []
    assert "Thao tác chỉ chạy sau khi bạn bấm Xác nhận trên thẻ xác nhận." in out["answer"]


def test_mark_all_read_graph_returns_ui_action(tmp_path):
    out = _ask(tmp_path, "đánh dấu tất cả thông báo là đã đọc", page="msm-machine-list")
    assert out["ui_action"] == {"type": "mark_all_read"}
    assert out["nav"] is None
    assert out["pending_ids"] == []
    assert "Thao tác chỉ chạy sau khi bạn bấm Xác nhận trên thẻ xác nhận." in out["answer"]


@pytest.mark.parametrize("active", [[MID], [MID, MID2]])
def test_active_set_open_machine_with_logout_keeps_targets_empty_and_keeps_ui_action(active):
    s = GraphSession([_answer("Đang thực hiện."), _answer("Đang thực hiện.")], active_set=active)
    st = s.ask("đăng xuất")
    assert st["targets"] == []
    assert st["used_active"] is False
    assert st["resolution_ids"] == []
    assert st["pending_intent"] == ""
    assert st["ui_action"] == {"type": "logout"}
    assert not any("[HỆ THỐNG] Bạn CHƯA gọi tool nào" in c for c in s.sent())


def test_logout_with_machine_id_in_text_does_not_yield_logout(tmp_path):
    out = _ask(tmp_path, f"đăng xuất máy {MID}", script=[_answer(f"Máy {MID} không thể đăng xuất.")],
               page="msm-machine-list")
    assert out.get("ui_action") is None


def test_mark_read_with_machine_id_does_not_yield_mark_read(tmp_path):
    out = _ask(tmp_path, f"đánh dấu máy {MID} đã đọc", script=[_answer("Không thể đánh dấu máy.")],
               page="msm-machine-list")
    assert out.get("ui_action") is None


def test_lam_sao_dang_xuat_does_not_yield_logout(tmp_path):
    out = _ask(tmp_path, "làm sao đăng xuất?", script=[_answer("Nhấn vào avatar để đăng xuất.")],
               page="msm-machine-list")
    assert out.get("ui_action") is None


def test_dang_xuat_o_dau_does_not_yield_logout(tmp_path):
    out = _ask(tmp_path, "đăng xuất ở đâu", script=[_answer("Ở góc trên bên phải.")],
               page="msm-machine-list")
    assert out.get("ui_action") is None


def test_model_called_logout_site_without_matching_intent_dropped():
    script = [_tool("l1", "logout_site"), _answer("Đã đăng xuất.")]
    st = GraphSession(script).ask(f"thông tin máy {MID}")
    assert st.get("ui_action") is None or st.get("ui_action", {}).get("type") != "logout"


def test_logout_site_after_search_machines_dropped():
    script = [
        _tool("s1", "search_machines", keyword="test"),
        _tool("l1", "logout_site"),
        _answer("Đang thực hiện."),
    ]
    st = GraphSession(script).ask("đăng xuất")
    assert st.get("ui_action") is None


def test_confirm_action_answer_is_not_a_fake_action():
    # 19/11: lượt "đăng xuất" đã có tool logout_site + thẻ xác nhận, nhưng câu trả lời "Đã soạn ... Xác nhận"
    # vẫn bị coi là bịa thao tác → trả FAKE_FALLBACK_GENERIC (H37 trong eval).
    out = {"answer": "Đã soạn lệnh đăng xuất. Bấm nút Xác nhận để thoát tài khoản.",
           "tool_calls": [{"tool": "logout_site", "ui_action": {"type": "logout"}}],
           "pending_ids": [], "ui_action": {"type": "logout"}}
    assert guards.fake_action("đăng xuất", out) is False


def test_confirm_action_claim_is_left_alone():
    out = guards.fix_claim({"answer": "Đã soạn lệnh đăng xuất. Bấm nút Xác nhận để thoát tài khoản.",
                            "tool_calls": [{"tool": "logout_site", "ui_action": {"type": "logout"}}],
                            "pending_ids": [], "ui_action": {"type": "logout"}})
    assert out["answer"].startswith("Đã soạn lệnh đăng xuất")


def test_highlight_does_not_excuse_a_fake_claim():
    out = {"answer": "Đã soạn thao tác chờ xác nhận.", "tool_calls": [],
           "pending_ids": [], "ui_action": {"type": "highlight"}}
    assert guards.fake_action("đăng xuất", out) is True


def test_past_tense_claims_rewritten_for_logout_and_mark_read():
    out_logout = guards.fix_ui_claim({
        "answer": "Đã đăng xuất thành công.",
        "tool_calls": [{"tool": "logout_site", "ui_action": {"type": "logout"}}],
        "pending_ids": [],
    })
    assert out_logout["answer"].startswith("Đang chờ bạn xác nhận")

    out_mark = guards.fix_ui_claim({
        "answer": "Đã đánh dấu tất cả thông báo đã đọc xong.",
        "tool_calls": [{"tool": "mark_notifications_read", "ui_action": {"type": "mark_all_read"}}],
        "pending_ids": [],
    })
    assert out_mark["answer"].startswith("Đang chờ bạn xác nhận")


def test_failed_logout_tool_gives_tool_manual():
    out = guards.fix_ui_claim({
        "answer": "Đã thực hiện.",
        "tool_calls": [{"tool": "logout_site", "error": "BAD_ARGS"}],
        "pending_ids": [],
    })
    assert out["answer"].startswith("Tôi chưa thực hiện được thao tác này (hệ thống báo BAD_ARGS).")
    assert "menu tài khoản" in out["answer"] or "Đăng xuất" in out["answer"]


def test_failed_mark_read_tool_gives_tool_manual():
    out = guards.fix_ui_claim({
        "answer": "Đã thực hiện.",
        "tool_calls": [{"tool": "mark_notifications_read", "error": "BAD_ARGS"}],
        "pending_ids": [],
    })
    assert out["answer"].startswith("Tôi chưa thực hiện được thao tác này (hệ thống báo BAD_ARGS).")
    assert "bảng thông báo" in out["answer"] or "quả chuông" in out["answer"]


def test_wave_d_tools_registered_and_intent_only():
    order = list(registry.ORDER)
    i = order.index("menu_search")
    assert order[i + 1:i + 3] == ["logout_site", "mark_notifications_read"]
    for name in ("logout_site", "mark_notifications_read"):
        assert registry.REGISTRY[name].kind == "read"
        assert name not in selection.select_tools("trang này làm gì", page="msm-machine-list")
