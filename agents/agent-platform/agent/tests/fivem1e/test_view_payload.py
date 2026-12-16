"""A1a D1: a tool's ``_view`` goes only to the per-turn collector and ``done.result.views``; never to state."""
import json

import pytest
from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e.service import Fivem1eService
from domain.fivem1e.tools import TOOLS
from fivem1e_fakes import FakeClient, ScriptedLLM, tool_call

VIEW = {"kind": "table", "title": "T", "columns": ["a"], "rows": [["1"]], "total": 1,
        "truncated": False, "note": None, "export_rows": [["1"]], "export_note": None}


@pytest.fixture
def view_tool(monkeypatch):
    """search_reports returns a fixed result with ``_view`` (and ``_llm`` when asked)."""
    box = {"result": {"matched": 1, "returned": 1, "truncated": False,
                      "reports": [{"report_id": "PCB_5M1E_20260107_0400"}]}}

    def fake(client, keyword: str = "", limit: int = 10):
        return {**json.loads(json.dumps(box["result"])), "_view": dict(VIEW)}

    monkeypatch.setitem(TOOLS["search_reports"], "fn", fake)
    return box


def _say(text: str) -> dict:
    return {"content": text, "tool_calls": []}


def _run(question: str = "Cho xem báo cáo", thread: str = "u:view", llm=None, svc=None):
    llm = llm or ScriptedLLM([{"content": "", "tool_calls": [tool_call("search_reports", {"keyword": ""})]},
                              _say("Có 1 báo cáo.")])
    svc = svc or Fivem1eService(llm=llm, checkpointer=MemorySaver())
    return svc, llm, list(svc.ask_stream(FakeClient(), thread, question))


def _no_underscore(value) -> bool:
    if isinstance(value, dict):
        return all(not str(k).startswith("_") and _no_underscore(v) for k, v in value.items())
    if isinstance(value, list):
        return all(_no_underscore(v) for v in value)
    return True


def test_tool_end_output_has_no_underscore_keys(view_tool):
    _, _, events = _run()
    end = next(e for e in events if e["type"] == "tool_end")
    assert end["output"] == view_tool["result"]
    assert _no_underscore(end["output"])


def test_executed_tools_have_no_view(view_tool):
    svc, _, events = _run()
    graph = svc.get_graph_for_client(FakeClient())
    state = graph.get_state(svc._cfg("u:view")).values
    assert state["executed_tools"][0]["result"] == view_tool["result"]
    assert _no_underscore(state["executed_tools"])
    assert _no_underscore(events[-1]["result"]["tool_calls"])
    assert "views" not in state
    assert events[-1]["result"]["views"] == [VIEW]


def test_answer_event_has_no_views(view_tool):
    _, _, events = _run()
    answer = next(e for e in events if e["type"] == "answer")
    assert set(answer) == {"type", "text", "tool_calls", "steps", "pills"}
    assert _no_underscore(answer["tool_calls"])
    assert "export_rows" not in json.dumps(answer, ensure_ascii=False)


def test_model_tool_message_has_no_view(view_tool):
    _, llm, _ = _run()
    tool_msgs = [m for m in llm.calls[1]["messages"] if m.get("role") == "tool"]
    assert json.loads(tool_msgs[0]["content"]) == view_tool["result"]


def test_llm_key_replaces_tool_message(monkeypatch):
    def fake(client, keyword: str = "", limit: int = 10):
        return {"matched": 1, "reports": [], "_llm": {"short": 1}, "_view": dict(VIEW)}

    monkeypatch.setitem(TOOLS["search_reports"], "fn", fake)
    _, llm, events = _run()
    tool_msgs = [m for m in llm.calls[1]["messages"] if m.get("role") == "tool"]
    assert tool_msgs[0]["content"] == '{"short": 1}'
    assert next(e for e in events if e["type"] == "tool_end")["output"] == {"matched": 1, "reports": []}


def test_error_result_gives_no_view(monkeypatch):
    def failing(client, keyword: str = "", limit: int = 10):
        return {"error": "BAD_ARGS", "message": "x", "_view": dict(VIEW)}

    monkeypatch.setitem(TOOLS["search_reports"], "fn", failing)
    _, _, events = _run()
    end = next(e for e in events if e["type"] == "tool_end")
    assert end["output"] == {"error": "BAD_ARGS", "message": "x"}
    assert events[-1]["result"]["views"] == []


def test_raising_tool_gives_no_view(monkeypatch):
    def boom(client, keyword: str = "", limit: int = 10):
        raise ValueError("hỏng")

    monkeypatch.setitem(TOOLS["search_reports"], "fn", boom)
    _, _, events = _run()
    assert events[-1]["type"] == "done"
    assert events[-1]["result"]["views"] == []


def test_views_reset_each_turn(view_tool):
    llm = ScriptedLLM([
        {"content": "", "tool_calls": [tool_call("search_reports", {"keyword": ""})]},
        _say("Có 1 báo cáo."),
        _say("Chào bạn."),
    ])
    svc, _, first = _run(llm=llm, thread="u:reset")
    assert first[-1]["result"]["views"] == [VIEW]
    _, _, second = _run(question="Cảm ơn", llm=llm, svc=svc, thread="u:reset")
    assert second[-1]["type"] == "done"
    assert second[-1]["result"]["views"] == []


def test_ask_returns_views_and_artifact(view_tool):
    llm = ScriptedLLM([{"content": "", "tool_calls": [tool_call("search_reports", {"keyword": ""})]},
                       _say("Có 1 báo cáo.")])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    out = svc.ask(FakeClient(), "u:ask", "Cho xem báo cáo")
    assert out["views"] == [VIEW]
    assert out["artifact"] is None
    assert _no_underscore(out["tool_calls"])


def test_routed_error_turn_drops_routed_views(monkeypatch):
    """context_node keeps routed results only when none failed; routed views follow them."""
    def fake_list(client, rank: str = "", **kw):
        return {"total": 1, "returned": 1, "truncated": False, "reports": [], "_view": dict(VIEW)}

    def bad_count(client, group_by: str, **kw):
        return {"error": "BAD_ARGS", "message": "x"}

    monkeypatch.setitem(TOOLS["list_reports"], "fn", fake_list)
    monkeypatch.setitem(TOOLS["count_reports"], "fn", bad_count)
    monkeypatch.setattr("domain.fivem1e.graph.nodes.plan_tool_calls", lambda *a, **k: [
        {"tool": "list_reports", "args": {"rank": "A"}}, {"tool": "count_reports", "args": {"group_by": "rank"}}])
    llm = ScriptedLLM([_say("Không rõ.")])
    _, _, events = _run(llm=llm, thread="u:routed")
    assert events[-1]["result"]["views"] == []
