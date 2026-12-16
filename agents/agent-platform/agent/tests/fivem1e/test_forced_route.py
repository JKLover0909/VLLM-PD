from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e.graph.nodes import _turn_user
from domain.fivem1e.guards import nudge_text
from domain.fivem1e.service import Fivem1eService
from fivem1e_fakes import FakeClient, ScriptedLLM


def _say(text: str) -> dict:
    return {"content": text, "tool_calls": []}


def test_failed_nudge_runs_planned_call_in_code():
    llm = ScriptedLLM([
        _say("Có 3 báo cáo mới."),
        _say("Có 5 báo cáo mới."),
        _say("Có 4 báo cáo, mới nhất là PCB_5M1E_20260107_0400."),
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    out = svc.ask(FakeClient(), "u:forced", "Danh sách báo cáo")

    assert len(llm.calls) == 3
    assert [c["tool"] for c in out["tool_calls"]] == ["search_reports"]
    assert out["tool_calls"][0]["args"] == {"keyword": ""}
    assert out["answer"] == "Có 4 báo cáo, mới nhất là PCB_5M1E_20260107_0400."
    last = llm.calls[2]["messages"]
    assert last[-2]["tool_calls"][0]["id"] == "call_guard_0_search_reports"
    assert last[-1]["role"] == "tool"


def test_forced_resets_each_turn():
    llm = ScriptedLLM([
        _say("Có 3 báo cáo mới."), _say("Có 5 báo cáo mới."), _say("Có 4 báo cáo."),
        _say("Có 3 báo cáo mới."), _say("Có 5 báo cáo mới."), _say("Có 4 báo cáo."),
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    svc.ask(FakeClient(), "u:forced2", "Danh sách báo cáo")
    out = svc.ask(FakeClient(), "u:forced2", "Danh sách báo cáo")

    assert [c["tool"] for c in out["tool_calls"]] == ["search_reports"]
    assert len(llm.calls) == 6


def test_guard_question_skips_the_nudge_message():
    msgs = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "Danh sách báo cáo"},
        {"role": "user", "content": nudge_text()},
    ]
    assert _turn_user(msgs) == "Danh sách báo cáo"
    assert _turn_user([{"role": "system", "content": "s"}]) == ""
