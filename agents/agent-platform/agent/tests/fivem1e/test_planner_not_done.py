import pytest
from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e import context as cx
from domain.fivem1e.intents import plan_tool_calls
from domain.fivem1e.service import Fivem1eService
from fivem1e_fakes import FakeClient, ScriptedLLM, tool_call

STEP5 = [("list_reports_by_step", {"step_id": 5, "status": "1"}),
         ("list_reports_by_step", {"step_id": 5, "status": "0"})]


def _pairs(specs: list[dict]) -> list[tuple[str, dict]]:
    return [(spec["tool"], spec["args"]) for spec in specs]


@pytest.mark.parametrize("question", [
    "Báo cáo chưa hoàn thành bước 5",
    "Liệt kê báo cáo chưa hoàn thành bước 5",
    "Báo cáo nào chưa xong bước 5",
    "Có bao nhiêu báo cáo chưa hoàn thành bước 5?",
    "Danh sách các báo cáo chưa được hoàn thành ở bước 5",
    "bao cao chua xong buoc so 5",
])
def test_not_done_step_routes_waiting_and_not_reached(question):
    assert _pairs(plan_tool_calls(question, [])) == STEP5
    assert _pairs(plan_tool_calls(question, [], broad=True)) == STEP5


@pytest.mark.parametrize("question", [
    "Có bao nhiêu báo cáo không bỏ qua bước 11",
    "Báo cáo nào chưa được duyệt ở bước 3",
    "Báo cáo hạng A chưa hoàn thành bước 5",
    "Báo cáo chưa hoàn thành bước 31",
    "Bộ phận nào có báo cáo chưa xong bước 5",
    "Báo cáo chưa hoàn thành bước 5 tháng 12",
    "Báo cáo chưa hoàn thành bước 5 và bước 6",
])
def test_other_negations_still_route_nothing(question):
    assert plan_tool_calls(question, []) == []


def test_not_done_step_runs_both_calls_before_one_llm_round():
    llm = ScriptedLLM([{"content": "Bước 5: 0 báo cáo đang chờ, 1 báo cáo chưa tới.", "tool_calls": []}])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    out = svc.ask(FakeClient(), "u:notdone", "Báo cáo chưa hoàn thành bước 5")

    assert [(c["tool"], c["args"]) for c in out["tool_calls"]] == STEP5
    assert len(llm.calls) == 1
    tools = [m for m in llm.calls[0]["messages"] if m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in tools] == ["call_route_0_list_reports_by_step",
                                                  "call_route_1_list_reports_by_step"]


def test_not_done_turn_keeps_ids_of_both_calls_and_no_step_scope():
    llm = ScriptedLLM([
        {"content": "", "tool_calls": [tool_call("list_reports", {"department": "C04"})]},
        {"content": "Có 1 báo cáo.", "tool_calls": []},
        {"content": "Bước 16: 1 báo cáo đang chờ, 1 báo cáo chưa tới.", "tool_calls": []},
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    client = FakeClient()

    svc.ask(client, "u:notdone-ids", "Bộ phận C04 có báo cáo nào?")
    svc.ask(client, "u:notdone-ids", "Báo cáo chưa hoàn thành bước 16")

    values = svc.get_graph_for_client(client).get_state(
        {"configurable": {"thread_id": "u:notdone-ids"}}).values
    assert values["entities"] == ["PCB_5M1E_20251216_0119", "PCB_5M1E_20260106_0200"]
    assert values["scope"] == {}


def test_scope_has_no_step_status_after_two_step_calls():
    one = {"tool": "list_reports_by_step", "args": {"step_id": 5, "status": "1"}, "result": {"reports": []}}
    two = {"tool": "list_reports_by_step", "args": {"step_id": 5, "status": "0"}, "result": {"reports": []}}
    assert cx.scope_from_calls([one]) == {"step_id": "5", "status": "1"}
    assert cx.scope_from_calls([one, two]) == {}


def test_turn_entities_merge_in_call_order_dedupe_and_cap():
    def call(tool, ids):
        return {"tool": tool, "args": {}, "result": {"reports": [{"report_id": i} for i in ids]}}
    executed = [call("list_reports_by_step", ["A", "B"]), call("get_report_detail", []),
                call("list_reports_by_step", ["B", "C"])]
    assert cx.turn_entities(executed) == ["A", "B", "C"]
    assert cx.turn_entities([call("list_reports", ["A"]), call("list_reports", ["B"])]) == ["B"]
    many = [call("list_reports_by_step", [f"R{i:02d}" for i in range(15)]),
            call("list_reports_by_step", [f"S{i:02d}" for i in range(15)])]
    assert len(cx.turn_entities(many)) == cx.MAX_ENTITIES
    assert cx.turn_entities([]) == []
