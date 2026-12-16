import json

from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e import compact
from domain.fivem1e import context as cx
from domain.fivem1e.service import Fivem1eService
from fivem1e_fakes import FakeClient, ScriptedLLM, tool_call


def _list(ids, tool="list_reports", **args):
    return {"tool": tool, "args": args, "result": {"total": len(ids), "reports": [{"report_id": i} for i in ids]}}


def test_entities_cap_equals_rows_the_model_sees():
    out = {"reports": [{"report_id": f"PCB_5M1E_20260101_{i:04d}"} for i in range(30)]}
    ids = cx.report_ids_from_output(out)
    shown = json.loads(compact.compact_tool_message("list_reports", out))["reports"]
    assert cx.MAX_ENTITIES == compact.MAX_ROWS
    assert ids == [row["report_id"] for row in shown]


def test_next_entities():
    detail_b = {"tool": "get_report_detail", "args": {}, "result": {"report": {"report_id": "B"}}}
    missing = {"tool": "get_report_detail", "args": {}, "result": {"found": False}}
    failed = {"tool": "list_reports", "args": {}, "result": {"error": "AMBIGUOUS_FILTER"}}
    assert cx.next_entities([]) is None
    assert cx.next_entities([missing]) is None
    assert cx.next_entities([failed]) is None
    assert cx.next_entities([_list([])]) == []
    assert cx.next_entities([_list(["A"]), _list([])]) == []
    assert cx.next_entities([_list([]), detail_b]) == ["B"]
    assert cx.next_entities([_list(["A", "C"])]) == ["A", "C"]
    step = "list_reports_by_step"
    assert cx.next_entities([_list(["A"], step, status="1"), _list([], step, status="0")]) == ["A"]
    assert cx.next_entities([_list([], step, status="1"), _list([], step, status="0")]) == []


def test_empty_list_turn_clears_entities_so_ordinal_asks():
    llm = ScriptedLLM([
        {"content": "", "tool_calls": [tool_call("list_reports", {"rank": "B"})]},
        {"content": "Có 2 báo cáo.", "tool_calls": []},
        {"content": "", "tool_calls": [tool_call("list_reports", {"rank": "C"})]},
        {"content": "Không có báo cáo hạng C.", "tool_calls": []},
        {"content": "Bạn muốn xem báo cáo nào?", "tool_calls": []},
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    svc.ask(FakeClient(), "u:empty", "Cho xem báo cáo")
    svc.ask(FakeClient(), "u:empty", "Cho xem báo cáo")
    svc.ask(FakeClient(), "u:empty", "Cái thứ 2 do ai duyệt?")
    last_user = llm.calls[-1]["messages"][-1]["content"]
    assert "báo cáo được nhắc tới" not in last_user
    assert "không xác định được báo cáo" in last_user
