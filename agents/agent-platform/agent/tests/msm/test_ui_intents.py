"""Intents ngôn ngữ/lịch sử, tool ui_action, bộ lọc và guard câu quá khứ (017 luồng C)."""
import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from conftest import MID, MID2, _tables
from fakes import FakeClient, FakeLLM, StubKB
from domain.msm import guards
from domain.msm.graph.build import build_graph
from domain.msm.graph.state import Ctx, load_tb
from domain.msm.tools import Toolbox, registry, selection, ui

UI_LANG = {"type": "language", "lang": "en"}
UI_HIST = {"type": "history", "op": "reload"}
NUDGE = "[HỆ THỐNG] Bạn CHƯA gọi tool nào"


@pytest.mark.parametrize("text,lang", [("đổi ngôn ngữ sang tiếng Anh", "en"), ("chuyển sang tiếng Nhật", "ja"),
    ("đổi ngôn ngữ sang tiếng Nhật", "ja"), ("chuyển sang tiếng Anh", "en"),
    ("đổi sang tiếng Việt", "vi"), ("switch to English", "en"), ("đổi sang tiếng Trung", "zh-Hans"),
    ("đổi ngôn ngữ giao diện sang tiếng Anh", "en"),
    ("chuyển trang web sang tiếng Nhật giúp tôi", "ja")])
def test_language_intent_parsed(text, lang):
    assert ui.language_intent(text) == lang


@pytest.mark.parametrize("text", ["đổi tên máy May11", "chuyển máy May11 sang lưu trữ", "ngôn ngữ nào được hỗ trợ?",
    "đổi mật khẩu ở đâu", "đổi ngôn ngữ",
    "chuyển câu này sang tiếng Anh", "chuyển văn bản sang tiếng Nhật",
    "Change the title to English", "chuyển đổi báo cáo sang tiếng Anh"])
def test_language_intent_negatives(text):
    assert ui.language_intent(text) is None


@pytest.mark.parametrize("text,op", [("quay lại", "back"), ("trở lại trang trước", "back"), ("tải lại trang", "reload"),
    ("làm mới trang", "reload"), ("reload", "reload")])
def test_history_intent_parsed(text, op):
    assert ui.history_intent(text) == op


@pytest.mark.parametrize("text", ["quay lại bước trước của form", "tải lại dữ liệu máy May11", "làm mới danh sách",
    "quay lại sau", "reload là gì?"])
def test_history_intent_negatives(text):
    assert ui.history_intent(text) is None


def test_intents_ignore_screen_prefix():
    prefix = "[Màn hình hiện tại: msm-machine-list]\n"
    assert ui.language_intent(prefix + "chuyển sang tiếng Anh") == "en"
    assert ui.history_intent(prefix + "tải lại trang") == "reload"


def test_language_intent_adds_no_write_tools():
    sel = selection.select_tools("đổi ngôn ngữ sang tiếng Anh")
    assert "switch_language" in sel
    assert not any(t.startswith("propose_") for t in sel)
    assert len(sel) <= 5


def test_language_switch_without_language_adds_no_write_tools():
    sel = selection.select_tools("đổi ngôn ngữ")
    assert not any(t.startswith("propose_") for t in sel)


def test_history_intent_selects_browser_history():
    sel = selection.select_tools("tải lại trang")
    assert "browser_history" in sel
    assert not any(t.startswith("propose_") for t in sel)


def test_quay_lai_does_not_start_form():
    assert guards.is_create_intent("quay lại") is False
    assert guards.should_fallback_create_form("quay lại") is False


def test_write_named_machine_and_archive_keep_write_tools():
    sel = selection.select_tools("đổi tên máy AGENT-T01 thành TestNew", linked=["AGENT-T01"])
    assert "propose_update_machine" in sel
    archive = selection.select_tools("chuyển máy May11 sang lưu trữ", linked=["May11"])
    assert any(t.startswith("propose_") for t in archive)


def test_navigation_query_still_selects_navigate_page():
    assert "navigate_page" in selection.select_tools("Chuyển đến màn hình kế hoạch MSA")


def test_ui_tools_registered_after_navigate_page():
    order = list(registry.ORDER)
    i = order.index("navigate_page")
    assert order[i + 1:i + 3] == ["switch_language", "browser_history"]
    assert registry.REGISTRY["switch_language"].kind == "read"
    assert registry.REGISTRY["browser_history"].kind == "read"


def test_ui_tools_return_future_tense_ui_action():
    tb = Toolbox(FakeClient(_tables()))
    lang = tb.call("switch_language", {"lang": "ja"})
    assert lang["ui_action"] == {"type": "language", "lang": "ja"}
    assert lang["message"].startswith("Đang")
    hist = tb.call("browser_history", {"op": "reload"})
    assert hist["ui_action"] == UI_HIST
    assert hist["message"].startswith("Đang")
    bad = tb.call("switch_language", {"lang": "xx"})
    assert bad["error"] and "ui_action" not in bad


def test_ui_action_dropped_after_model_search_docs():
    calls = [{"tool": "browser_history", "ui_action": UI_HIST},
             {"tool": "search_docs", "args": {"query": "tải lại trang"}, "error": None}]
    assert ui.filter_ui_action(calls, "tải lại trang") is False


def test_ui_action_kept_with_docs_grounding():
    calls = [{"tool": "browser_history", "ui_action": UI_HIST},
             {"tool": "search_docs", "origin": "docs"}]
    assert ui.filter_ui_action(calls, "tải lại trang") is True


def test_ui_action_dropped_when_intent_missing():
    assert ui.filter_ui_action([{"tool": "switch_language", "ui_action": UI_LANG}], "xin chào") is False


def test_ui_action_dropped_after_other_tool():
    calls = [{"tool": "switch_language", "ui_action": UI_LANG},
             {"tool": "search_machines", "error": None}]
    assert ui.filter_ui_action(calls, "đổi ngôn ngữ sang tiếng Anh") is False


def test_ui_action_kept_next_to_navigate_page():
    calls = [{"tool": "browser_history", "ui_action": UI_HIST},
             {"tool": "navigate_page", "nav": {"url": "/x"}}]
    assert ui.filter_ui_action(calls, "tải lại trang") is True


def test_ui_action_filter_absent_returns_false():
    assert ui.filter_ui_action([], "tải lại trang") is False


def test_ui_action_dropped_when_value_mismatches_intent():
    calls_ja = [{"tool": "switch_language", "ui_action": {"type": "language", "lang": "ja"}}]
    assert ui.filter_ui_action(calls_ja, "đổi sang tiếng Anh") is False
    calls_reload = [{"tool": "browser_history", "ui_action": {"type": "history", "op": "reload"}}]
    assert ui.filter_ui_action(calls_reload, "quay lại") is False


def test_past_tense_claim_rewritten():
    out = guards.fix_ui_claim({"answer": "Đã đổi ngôn ngữ", "tool_calls": [{"ui_action": UI_LANG}],
                               "pending_ids": []})
    assert out["answer"].startswith("Đang đổi ngôn ngữ")
    low = guards.fix_ui_claim({"answer": "đã chuyển sang tiếng Anh", "tool_calls": [{"ui_action": UI_LANG}],
                               "pending_ids": []})
    assert low["answer"].startswith("đang chuyển")
    for phrase in ("đã quay lại trang trước", "đã tải lại trang"):
        assert guards.fix_ui_claim({"answer": phrase, "tool_calls": [{"ui_action": UI_HIST}],
                                    "pending_ids": []})["answer"].startswith("đang")


@pytest.mark.parametrize("phrase", [
    "Tôi đã thực hiện đổi sang tiếng Anh.",
    "Thao tác đã áp dụng lên trang web.",
    "Cài đặt xong.",
    "Đã xong.",
    "Đổi ngôn ngữ thành công.",
    "Thành công.",
])
def test_extended_claims_rewritten_with_ui_action(phrase):
    out = guards.fix_ui_claim({"answer": phrase, "tool_calls": [{"ui_action": UI_LANG}], "pending_ids": []})
    low = out["answer"].lower()
    assert "đã thực hiện" not in low
    assert "đã áp dụng" not in low
    assert "xong" not in low
    assert "thành công" not in low


@pytest.mark.parametrize("phrase", [
    "Tôi đã thực hiện đổi tên máy.",
    "Đã áp dụng cấu hình.",
    "Đã xong việc kiểm tra.",
    "Cập nhật thành công.",
])
def test_extended_claims_untouched_without_ui_action(phrase):
    out = {"answer": phrase, "tool_calls": [{"tool": "search_machines"}], "pending_ids": []}
    assert guards.fix_ui_claim(dict(out))["answer"] == phrase


def test_dropped_ui_action_without_error_replaces_success_claim():
    out = guards.fix_ui_claim({
        "answer": "Đã đổi ngôn ngữ thành công.",
        "tool_calls": [{"tool": "switch_language", "error": None}],
        "pending_ids": [],
    })
    assert out["answer"].startswith("Tôi chưa thực hiện được thao tác này.")
    assert "hệ thống báo" not in out["answer"]


def test_errored_ui_tool_includes_error_in_fallback():
    out = guards.fix_ui_claim({
        "answer": "Đã đổi ngôn ngữ.",
        "tool_calls": [{"tool": "switch_language", "error": "BAD_ARGS"}],
        "pending_ids": [],
    })
    assert out["answer"].startswith("Tôi chưa thực hiện được thao tác này (hệ thống báo BAD_ARGS).")


def test_past_tense_ignored_without_ui_action():
    out = {"answer": "Đã đổi tên máy May11", "tool_calls": [{"tool": "search_machines"}], "pending_ids": []}
    assert guards.fix_ui_claim(dict(out))["answer"] == out["answer"]


def _answer(text):
    return {"content": text, "tool_calls": []}


def _tool(cid, name, **args):
    return {"content": "", "tool_calls": [{"id": cid, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]}


class GraphSession:
    def __init__(self, script, active_set=None):
        self.client = FakeClient(_tables(), username="admin")
        self.tb = Toolbox(self.client, kb=StubKB())
        self.llm = FakeLLM(script)
        self.graph = build_graph(InMemorySaver())
        self.cfg = {"configurable": {"thread_id": "t"}, "recursion_limit": 80}
        self.active_set = active_set

    def ask(self, text):
        load_tb(self.tb, self.graph.get_state(self.cfg).values)
        self.tb.llm = self.llm
        payload = {"input": {"type": "ask", "text": text}}
        if self.active_set:
            payload["active_set"] = list(self.active_set)
        return self.graph.invoke(payload, config=self.cfg, context=Ctx(self.tb, self.llm), durability="exit")

    def sent(self):
        return [m.get("content") or "" for call in self.llm.calls for m in call["messages"]
                if m.get("role") == "user"]


def test_language_fallback_with_active_set_does_not_nudge():
    script = [_answer("Đang đổi ngôn ngữ sang English…"), _answer("Đang đổi ngôn ngữ sang English…")]
    s = GraphSession(script, active_set=[MID])
    st = s.ask("chuyển sang tiếng Anh")
    assert st["ui_action"] == {"type": "language", "lang": "en"}
    assert st["nav"] is None
    assert not any(NUDGE in content for content in s.sent())


def test_language_with_many_active_machines_skips_machine_clarify():
    script = [_answer("Đang đổi ngôn ngữ sang English…")]
    st = GraphSession(script, active_set=[MID, MID2]).ask("chuyển sang tiếng Anh")
    assert st["ui_action"] == {"type": "language", "lang": "en"}
    assert "máy nào" not in (st.get("answer") or "")


def test_history_fallback_returns_ui_action():
    script = [_answer("Đang tải lại trang…"), _answer("Đang tải lại trang…")]
    st = GraphSession(script).ask("tải lại trang")
    assert st["ui_action"] == UI_HIST
    assert st["nav"] is None


def test_language_without_language_has_no_ui_action():
    st = GraphSession([_answer("Bạn muốn đổi sang ngôn ngữ nào?")]).ask("đổi ngôn ngữ")
    assert st.get("ui_action") is None


def test_graph_drops_ui_action_after_model_search_docs():
    script = [_tool("s1", "search_docs", query="tải lại trang"),
              _tool("h1", "browser_history", op="reload"),
              _answer("Đang tải lại trang…")]
    st = GraphSession(script).ask("tải lại trang")
    assert st.get("ui_action") is None
    assert st["nav"] is None


@pytest.mark.parametrize("arg,code", [("tiếng Nhật", "ja"), ("English", "en"), ("tiếng Trung", "zh-Hans"),
                                      ("tiếng Việt", "vi"), ("ja", "ja"), ("zh-Hans", "zh-Hans")])
def test_switch_language_accepts_names_and_codes(arg, code):
    assert ui.switch_language(None, arg)["ui_action"] == {"type": "language", "lang": code}


@pytest.mark.parametrize("arg", ["", "klingon", "fr", "ngôn ngữ nào đó"])
def test_switch_language_rejects_unknown(arg):
    assert ui.switch_language(None, arg).get("error") == "BAD_ARGS"
