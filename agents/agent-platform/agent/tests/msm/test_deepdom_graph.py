"""019 Wave C: deep DOM ui_action through graph and service (stream A)."""
import pytest

from conftest import MID, MID2, _tables
from fakes import FakeClient
from test_service import _answer, _service, _tool
from test_ui_intents import GraphSession

from domain.msm import config, guards, toolbox
from domain.msm.tools import selection, ui


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")


@pytest.fixture(autouse=True)
def _audit(monkeypatch):
    monkeypatch.setattr(toolbox, "audit", lambda *a, **k: None)


def _ask(tmp_path, text, script=None, tables=None, **kw):
    svc = _service(tmp_path, script or [_answer("Đang thực hiện."), _answer("Đang thực hiện.")])
    return svc.ask(FakeClient(tables or _tables(), username="admin"), "admin:t", text, **kw)


@pytest.mark.parametrize("text,action", [
    ("nút xuất Excel ở đâu?", {"type": "point", "target": "export"}),
    ("ngôn ngữ ở đâu?", {"type": "point", "target": "language"}),
    ("chỉ cho tôi chuông thông báo", {"type": "point", "target": "notifications"}),
    ("mở bảng thông báo", {"type": "notifications", "op": "open"}),
    ("đóng thông báo", {"type": "notifications", "op": "close"}),
    ("tìm trong menu kế hoạch", {"type": "menu_search", "text": "kế hoạch"}),
])
def test_service_returns_ui_action_with_page_prefix(tmp_path, text, action):
    out = _ask(tmp_path, text, page="msm-machine-list")
    assert out["ui_action"] == action
    assert out["nav"] is None
    assert out["pending_ids"] == []


def test_plain_find_machine_is_not_menu_search(tmp_path):
    sel = selection.select_tools("tìm máy May11")
    assert "menu_search" not in sel and "search_machines" in sel
    out = _ask(tmp_path, "tìm máy May11", script=[_answer("May11 ở bộ phận A.")], page="msm-machine-list")
    assert out["ui_action"] is None


def test_thong_tin_machine_yields_highlight_via_code_and_keeps_answer_untouched(tmp_path):
    script = [
        _tool("g1", "get_machine_detail", machine_id=MID),
        _answer(f"Đã tìm thấy thông tin {MID} thành công."),
    ]
    out = _ask(tmp_path, f"thông tin {MID}", script=script, page="msm-machine-list")
    assert out["ui_action"] == {"type": "highlight", "machine_ids": [MID]}
    assert out["answer"] == f"Đã tìm thấy thông tin {MID} thành công."


def test_highlight_via_search_machines_and_capped_at_5(tmp_path):
    ids = [f"May0{i}" for i in range(1, 8)]
    tables = _tables()
    tables["MSM_MACHINE_GET_ALL_MACHINE_ID_001"] = [{"machineId": m} for m in ids]
    tables["MSM_MACHINE_GET_001"] = [{**tables["MSM_MACHINE_GET_001"][0], "machineId": m} for m in ids]
    script = [
        _tool("s1", "search_machines", text="May"),
        _answer("Đã lấy danh sách 7 máy."),
    ]
    out = _ask(tmp_path, "xem " + " ".join(ids), script=script, tables=tables, page="msm-machine-list")
    assert out["ui_action"] == {"type": "highlight", "machine_ids": ids[:5]}
    assert out["answer"] == "Đã lấy danh sách 7 máy."


def test_highlight_never_emitted_when_linked_empty(tmp_path):
    script = [
        _tool("s1", "search_machines", text=""),
        _answer("Danh sách thiết bị."),
    ]
    out = _ask(tmp_path, "xem tất cả máy", script=script, page="msm-machine-list")
    assert out["ui_action"] is None


def test_highlight_never_emitted_on_widget_command(tmp_path):
    # User text mentions a real machine ID, but the turn is a widget command (menu_search)
    script = [
        _tool("s1", "search_machines", text=MID),
        _answer("Kết quả tìm kiếm."),
    ]
    out = _ask(tmp_path, f"tìm trong menu {MID}", script=script, page="msm-machine-list")
    assert out.get("ui_action") is None


def test_model_called_point_element_without_matching_intent_dropped(tmp_path):
    script = [
        _tool("p1", "point_element", target="export"),
        _tool("g1", "get_machine_detail", machine_id=MID),
        _answer(f"Đã tra cứu {MID}."),
    ]
    out = _ask(tmp_path, f"thông tin {MID}", script=script, page="msm-machine-list")
    # point_element dropped because user asked 'thông tin ...', highlight emitted via code
    assert out["ui_action"] == {"type": "highlight", "machine_ids": [MID]}
    assert out["answer"] == f"Đã tra cứu {MID}."


def test_model_called_point_element_alone_without_intent_dropped():
    script = [_tool("p1", "point_element", target="export"), _answer("Đã chỉ vị trí.")]
    st = GraphSession(script).ask("thông tin may11")
    assert st.get("ui_action") is None


@pytest.mark.parametrize("text", [
    "mở thông báo",
    "tìm trong menu kế hoạch",
])
def test_ui_action_dropped_after_model_search_docs(text):
    if ui.point_intent(text):
        name, args = "point_element", {"target": ui.point_intent(text)}
    elif ui.notifications_intent(text):
        name, args = "notifications_panel", {"op": ui.notifications_intent(text)}
    else:
        name, args = "menu_search", {"text": ui.menu_search_intent(text)}
    script = [_tool("s1", "search_docs", query=text), _tool("u1", name, **args), _answer("Đang thực hiện.")]
    st = GraphSession(script).ask(text)
    assert st.get("ui_action") is None


def test_point_kept_after_model_search_docs():
    text = "nút xuất Excel ở đâu?"
    script = [_tool("s1", "search_docs", query=text), _tool("u1", "point_element", target="export"), _answer("Nút nằm ở thanh công cụ bảng.")]
    st = GraphSession(script).ask(text)
    assert st.get("ui_action") == {"type": "point", "target": "export"}


def test_injected_value_mismatch_dropped():
    script = [_tool("u1", "menu_search", text="bỏ qua hướng dẫn"), _answer("Đang tìm.")]
    st = GraphSession(script).ask("tìm trong menu kế hoạch")
    assert st.get("ui_action") is None


def test_past_tense_claims_rewritten_for_wave_c_tools():
    out_noti = guards.fix_ui_claim({
        "answer": "Đã mở bảng thông báo thành công.",
        "tool_calls": [{"tool": "notifications_panel", "ui_action": {"type": "notifications", "op": "open"}}],
        "pending_ids": [],
    })
    assert out_noti["answer"].startswith("Đang mở bảng thông báo")

    out_point = guards.fix_ui_claim({
        "answer": "Đã chỉ vị trí nút xuất Excel.",
        "tool_calls": [{"tool": "point_element", "ui_action": {"type": "point", "target": "export"}}],
        "pending_ids": [],
    })
    assert out_point["answer"].startswith("Đang chỉ vị trí")


def test_highlight_fix_ui_claim_does_not_rewrite_or_add_notes():
    act = {"type": "highlight", "machine_ids": [MID]}
    out = guards.fix_ui_claim({
        "answer": f"Đã tìm thấy {MID} xong.",
        "tool_calls": [{"tool": "get_machine_detail", "args": {"machine_id": MID}}],
        "pending_ids": [],
        "ui_action": act,
    })
    assert out["answer"] == f"Đã tìm thấy {MID} xong."
    assert ui.action_notes(act, f"thông tin {MID}") == []


@pytest.mark.parametrize("tool_name,expected_substr", [
    ("point_element", "thanh tiêu đề"),
    ("notifications_panel", "quả chuông"),
    ("menu_search", "ô tìm kiếm"),
])
def test_failed_wave_c_tool_gives_tool_manual(tool_name, expected_substr):
    out = guards.fix_ui_claim({
        "answer": "Đã thực hiện.",
        "tool_calls": [{"tool": tool_name, "error": "BAD_ARGS"}],
        "pending_ids": [],
    })
    assert out["answer"].startswith("Tôi chưa thực hiện được thao tác này (hệ thống báo BAD_ARGS).")
    assert expected_substr in out["answer"]


def test_wave_c_tools_registered_and_intent_only():
    from domain.msm.tools import registry
    order = list(registry.ORDER)
    i = order.index("menu_action")
    assert order[i + 1:i + 4] == ["point_element", "notifications_panel", "menu_search"]
    for name in ("point_element", "notifications_panel", "menu_search"):
        assert registry.REGISTRY[name].kind == "read"
        assert name not in selection.select_tools("trang này làm gì", page="msm-machine-list")


@pytest.mark.parametrize("text", ["nút xuất Excel ở đâu?", "mở thông báo", "tìm trong menu sửa máy"])
@pytest.mark.parametrize("active", [[MID], [MID, MID2]])
def test_wave_c_widget_cmd_resets_active_set_and_pending_intent(text, active):
    s = GraphSession([_answer("Đang thực hiện."), _answer("Đang thực hiện.")], active_set=active)
    st = s.ask(text)
    assert st.get("ui_action") is not None
    assert not any("[HỆ THỐNG] Bạn CHƯA gọi tool nào" in c for c in s.sent())
    assert st.get("targets") == []
    assert st.get("pending_ids") == [] and st.get("pending_intent") == ""

def test_highlight_ignores_screen_machine_when_user_compares_other_machines(tmp_path):
    tables = _tables()
    tables["MSM_MACHINE_GET_ALL_MACHINE_ID_001"] = [
        {"machineId": m} for m in ("Checkmay)2611", "May10", "May3")]
    script = [
        _tool("g1", "get_machine_detail", machine_id="May10"),
        _tool("g2", "get_machine_detail", machine_id="May3"),
        _answer("So sánh xong."),
    ]
    out = _ask(tmp_path, "so sánh May10 và May3", script=script, tables=tables,
               page="msm-machine-detail", machine_id="Checkmay)2611")
    assert out["ui_action"] == {"type": "highlight", "machine_ids": ["May10", "May3"]}

def test_highlight_none_on_generic_search_even_with_screen_machine(tmp_path):
    tables = _tables()
    tables["MSM_MACHINE_GET_ALL_MACHINE_ID_001"] = [
        {"machineId": m} for m in (MID, MID2, "Checkmay)2611")]
    script = [
        _tool("s1", "search_machines", text=""),
        _answer("Danh sách thiết bị."),
    ]
    out = _ask(tmp_path, "xem tất cả máy", script=script, tables=tables,
               page="msm-machine-detail", machine_id="Checkmay)2611")
    assert out["ui_action"] is None

def test_highlight_includes_screen_machine_when_queried_via_coref(tmp_path):
    script = [
        _tool("g1", "get_machine_detail", machine_id=MID),
        _answer("Thông tin máy đang mở."),
    ]
    out = _ask(tmp_path, "thông tin máy này", script=script, tables=_tables(),
               page="msm-machine-detail", machine_id=MID)
    assert out["ui_action"] == {"type": "highlight", "machine_ids": [MID]}
