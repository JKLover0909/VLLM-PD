import threading

from langgraph.checkpoint.memory import MemorySaver

import pytest

from domain.fivem1e import context as cx
from domain.fivem1e.intents import names_own_scope
from domain.fivem1e.text import fold
from domain.fivem1e.service import Fivem1eService
from fivem1e_fakes import BlockingLLM, FakeClient, ScriptedLLM, tool_call

HINT_B01 = ("[Hệ thống: Phạm vi lượt trước: bộ phận B01. "
            "Nếu câu hỏi không nêu phạm vi khác, giữ phạm vi này.]")


def _say(text: str) -> dict:
    return {"content": text, "tool_calls": []}


def _list(args: dict) -> dict:
    return {"content": "", "tool_calls": [tool_call("list_reports", args)]}


def test_scope_from_calls_takes_filters_of_last_list_call():
    executed = [
        {"tool": "lookup_department", "args": {"query": "Khoan laser"}, "result": {}},
        {"tool": "list_reports", "args": {"department": "B01", "rank": "A", "limit": 5}, "result": {}},
    ]
    assert cx.scope_from_calls(executed) == {"department": "B01", "rank": "A"}
    assert cx.scope_from_calls([
        {"tool": "list_reports_by_step", "args": {"step_id": 16, "status": "2"}, "result": {}},
    ]) == {"step_id": "16", "status": "2"}
    assert cx.scope_from_calls([{"tool": "count_reports", "args": {"group_by": "rank"}, "result": {}}]) == {}
    assert cx.scope_from_calls([{"tool": "get_report_detail", "args": {"report_id": "x"}, "result": {}}]) == {}
    assert cx.scope_from_calls([]) == {}
    assert cx.scope_from_calls([
        {"tool": "list_reports", "args": {"department": "B01"}, "result": {}},
        {"tool": "list_reports", "args": {"department": "ZZZ"}, "result": {"error": "boom"}},
    ]) == {"department": "B01"}
    assert cx.scope_from_calls([
        {"tool": "list_reports", "args": {"drbfm": True, "customer_report": False}, "result": {}},
    ]) == {"drbfm": "có", "customer_report": "không"}


def test_scope_text_and_hint():
    assert cx.scope_text({"department": "B01", "rank": "A", "waiting_step": "12"}) == (
        "bộ phận B01, hạng A, đang chờ bước 12")
    assert cx.scope_text({"step_id": "16", "status": "2"}) == "đã xong bước 16"
    assert cx.scope_text({"drbfm": "có", "customer_report": "không"}) == "DRBFM có, báo khách hàng không"
    assert cx.with_scope_hint("Bước nào chậm nhất", {"department": "B01"}) == (
        "Bước nào chậm nhất\n" + HINT_B01)
    assert cx.with_scope_hint("Bước nào chậm nhất", {}) == "Bước nào chậm nhất"
    assert cx.with_scope_hint("Bước nào chậm nhất", None) == "Bước nào chậm nhất"


def test_second_turn_without_scope_gets_previous_department_hint():
    llm = ScriptedLLM([
        _list({"department": "B01"}),
        _say("Bộ phận B01 có 1 báo cáo đang chờ bước 16."),
        _list({"department": "B01"}),
        _say("Bước 16 đang xử lý chậm nhất."),
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    svc.ask(FakeClient(), "u:scope", "Bộ phận Khoan laser, X-Via có báo cáo nào đang kẹt?")
    svc.ask(FakeClient(), "u:scope", "Báo cáo nào lâu nhất?")

    turn2 = llm.calls[2]["messages"]
    assert turn2[-1] == {"role": "user", "content": "Báo cáo nào lâu nhất?\n" + HINT_B01}
    assert all("Phạm vi lượt trước" not in m.get("content", "") for m in turn2[:-1])
    assert "Phạm vi lượt trước" not in llm.calls[0]["messages"][-1]["content"]


def test_no_hint_on_routed_small_talk_or_unfiltered_previous_turn():
    llm = ScriptedLLM([
        _list({"department": "B01"}),
        _say("Có 1 báo cáo."),
        _say("Chào bạn."),
        _say("Có 2 báo cáo hạng A và 2 báo cáo hạng B."),
        _say("Bước 16 chậm nhất."),
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    svc.ask(FakeClient(), "u:scope2", "Bộ phận B01 có báo cáo nào đang kẹt?")
    svc.ask(FakeClient(), "u:scope2", "Xin chào")
    assert llm.calls[2]["messages"][-1]["content"] == "Xin chào"
    svc.ask(FakeClient(), "u:scope2", "Đếm báo cáo theo hạng")
    assert "Phạm vi lượt trước" not in llm.calls[3]["messages"][-3]["content"]
    svc.ask(FakeClient(), "u:scope2", "Báo cáo nào lâu nhất?")
    assert llm.calls[4]["messages"][-1]["content"] == "Báo cáo nào lâu nhất?"


@pytest.mark.parametrize("question", [
    "Liệt kê báo cáo hạng A",
    "Bộ phận C04 thì sao?",
    "Bước 12 có bao nhiêu báo cáo?",
    "Tất cả báo cáo đang chờ bước nào?",
    "Toàn bộ hệ thống chậm ở bước nào?",
    "Mọi bộ phận thì sao?",
    "Có bao nhiêu báo cáo đang chờ",
    "Liệt kê báo cáo hạng A hoặc B",
    "Báo cáo tháng 12 chậm ở bước nào?",
])
def test_names_own_scope(question):
    assert names_own_scope(fold(question))


@pytest.mark.parametrize("question", ["Bước nào đang xử lý chậm nhất", "Báo cáo nào lâu nhất?"])
def test_question_without_scope_is_not_own_scope(question):
    assert not names_own_scope(fold(question))


@pytest.mark.parametrize("question", ["Có bao nhiêu báo cáo đang chờ", "Liệt kê báo cáo hạng A hoặc B"])
def test_question_with_own_scope_gets_no_hint(question):
    llm = ScriptedLLM([
        _list({"department": "B01"}),
        _say("Có 1 báo cáo."),
        _say("Tôi cần tra cứu thêm."),
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    svc.ask(FakeClient(), "u:own", "Bộ phận B01 có báo cáo nào đang kẹt?")
    svc.ask(FakeClient(), "u:own", question)

    assert llm.calls[2]["messages"][-1] == {"role": "user", "content": question}


def test_detail_turn_clears_scope():
    llm = ScriptedLLM([
        _list({"department": "B01"}),
        _say("Có 1 báo cáo."),
        {"content": "", "tool_calls": [tool_call("get_report_detail", {"report_id": "PCB_5M1E_20251216_0119"})]},
        _say("Báo cáo đang chờ bước 16."),
        _say("Bước 16 chậm nhất."),
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    svc.ask(FakeClient(), "u:scope3", "Bộ phận B01 có báo cáo nào đang kẹt?")
    svc.ask(FakeClient(), "u:scope3", "Chi tiết PCB_5M1E_20251216_0119")
    svc.ask(FakeClient(), "u:scope3", "Báo cáo nào lâu nhất?")

    assert llm.calls[4]["messages"][-1]["content"] == "Báo cáo nào lâu nhất?"


def test_cancelled_turn_keeps_previous_scope():
    started, release = threading.Event(), threading.Event()
    llm = BlockingLLM([
        _list({"department": "B01"}),
        _say("Có 1 báo cáo."),
        _say("Có 2 báo cáo hạng A."),
    ], started, release, block_on_call=2)
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    client = FakeClient()

    svc.ask(client, "u:scope-cancel", "Bộ phận B01 có báo cáo nào đang kẹt?")
    it = svc.ask_stream(client, "u:scope-cancel", "Liệt kê báo cáo hạng A")
    try:
        assert [next(it)["type"] for _ in range(4)] == ["plan", "tool_start", "tool_end", "llm_wait"]
        assert started.wait(2)
        svc.stop("u:scope-cancel")
    finally:
        release.set()
    assert [e["type"] for e in it] == ["error"]

    values = svc.get_graph_for_client(client).get_state(
        {"configurable": {"thread_id": "u:scope-cancel"}}).values
    assert values["scope"] == {"department": "B01"}
