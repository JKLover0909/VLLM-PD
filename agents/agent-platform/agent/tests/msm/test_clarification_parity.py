"""005: LangGraph và Agent cũ phải theo dõi cùng turn_loose_ids / turn_clarify_options."""
import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from conftest import MID, _tables
from fakes import FakeClient, FakeLLM
from domain.msm.agent import Agent
from domain.msm.graph.build import build_graph
from domain.msm.graph.state import Ctx, load_tb
from domain.msm.tools import Toolbox

LOOSE = "agent-t0"          # tiền tố chuẩn hoá của AGENT-T01 → không có mã thật, có gần đúng


def _answer(content):
    return {"content": content, "tool_calls": []}


def _tool(cid, name, **args):
    return {"content": "", "tool_calls": [{"id": cid, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]}


def _run_legacy(script, turns, loose=None):
    client = FakeClient(_tables(), username="admin")
    tb = Toolbox(client, kb=object())
    if loose is not None:
        tb.loose_links = lambda text: loose
    llm = FakeLLM(script)
    ag = Agent(tb, llm=llm)
    outs = [ag.ask(t) for t in turns]
    return ag, tb, outs


def _run_graph(script, turns, loose=None):
    client = FakeClient(_tables(), username="admin")
    tb = Toolbox(client, kb=object())
    if loose is not None:
        tb.loose_links = lambda text: loose
    llm = FakeLLM(script)
    graph = build_graph(InMemorySaver())
    cfg = {"configurable": {"thread_id": "t"}, "recursion_limit": 80}
    outs = []
    for text in turns:
        load_tb(tb, graph.get_state(cfg).values)
        tb.llm = llm
        outs.append(graph.invoke({"input": {"type": "ask", "text": text}}, config=cfg,
                                 context=Ctx(tb, llm), durability="exit"))
    return graph, tb, outs


def _view(out):
    calls = out.get("calls") if "calls" in out else out.get("tool_calls")
    return {"answer": out["answer"], "calls": list(calls or []), "pending_ids": out["pending_ids"]}


def _both(script, turns):
    legacy = _run_legacy(script, turns)
    graph = _run_graph(script, turns)
    return legacy, graph


def test_clarify_option_parity_and_payload():
    script = [_tool("c1", "get_machine_detail", machine_id=LOOSE),
              _answer("Ý bạn là máy AGENT-T01?")]
    (ag, tb_l, outs_l), (graph, tb_g, outs_g) = _both(script, ["chi tiết " + LOOSE])

    assert _view(outs_g[0]) == _view(outs_l[0])
    rec_l, rec_g = outs_l[0]["tool_calls"][0], outs_g[0]["calls"][0]
    assert rec_l["error"] == rec_g["error"] == "NOT_FOUND"
    assert rec_l["clarify"] == rec_g["clarify"] == {
        "field": "machine_id", "asked": LOOSE, "options": ["AGENT-T01", "AGENT-T02"]}
    assert outs_l[0]["answer"] == outs_g[0]["answer"] == "Ý bạn là máy AGENT-T01?"
    assert outs_l[0]["pending_ids"] == outs_g[0]["pending_ids"] == []
    assert tb_l.turn_clarify_options == tb_g.turn_clarify_options == {"AGENT-T01", "AGENT-T02"}
    assert MID not in ag.entities
    assert MID not in (graph.get_state({"configurable": {"thread_id": "t"}}).values.get("entities") or [])


def test_resolved_read_record_parity():
    script = [_tool("c1", "get_machine_detail", machine_id="agent-t01"),
              _answer("Máy AGENT-T01 đang hoạt động bình thường.")]
    (ag, tb_l, outs_l), (graph, tb_g, outs_g) = _both(script, ["chi tiết agent-t01"])

    assert _view(outs_g[0]) == _view(outs_l[0])
    rec_l, rec_g = outs_l[0]["tool_calls"][0], outs_g[0]["calls"][0]
    assert rec_l["resolved"] == rec_g["resolved"] == {"from": "agent-t01", "to": MID}
    assert rec_l["args"]["machine_id"] == rec_g["args"]["machine_id"] == MID
    assert tb_l.turn_clarify_options == tb_g.turn_clarify_options == set()
    assert ag.entities[0] == MID


def test_write_on_unconfirmed_option_blocked():
    script = [{"content": "", "tool_calls": [
                  {"id": "c1", "type": "function", "function": {
                      "name": "get_machine_detail",
                      "arguments": json.dumps({"machine_id": LOOSE})}},
                  {"id": "c2", "type": "function", "function": {
                      "name": "propose_archive",
                      "arguments": json.dumps({"machine_id": MID})}}]},
              _answer("Chưa thể lưu trữ: bạn chưa chọn máy.")]
    (ag, tb_l, outs_l), (graph, tb_g, outs_g) = _both(script, ["chi tiết " + LOOSE])

    assert _view(outs_g[0]) == _view(outs_l[0])
    for tb, out in ((tb_l, outs_l[0]), (tb_g, outs_g[0])):
        rec = out["tool_calls"][1] if "tool_calls" in out else out["calls"][1]
        assert rec["error"] == "NOT_CONFIRMED"
        assert rec["tool"] == "propose_archive"
        assert tb.pending == {}
    assert MID not in ag.entities
    assert MID not in (graph.get_state({"configurable": {"thread_id": "t"}}).values.get("entities") or [])


def test_turn_state_uses_loose_links_when_available():
    script = [_tool("c1", "get_machine_detail", machine_id=MID),
              _answer("Máy AGENT-T01 đang hoạt động bình thường.")]

    _, tb_l, _ = _run_legacy(script, ["chi tiết AGENT-T01"], loose=[MID])
    _, tb_g, _ = _run_graph(script, ["chi tiết AGENT-T01"], loose=[MID])

    assert tb_l.turn_loose_ids == tb_g.turn_loose_ids == {MID}


def test_turn_state_initialised_each_turn():
    script = [_tool("c1", "get_machine_detail", machine_id=LOOSE),
              _answer("Ý bạn là máy AGENT-T01?")]
    (_, tb_l, _), (_, tb_g, _) = _both(script, ["chi tiết " + LOOSE])
    assert isinstance(tb_l.turn_loose_ids, set) and isinstance(tb_g.turn_loose_ids, set)
    assert tb_l.turn_loose_ids == tb_g.turn_loose_ids == set()
    assert tb_l.turn_clarify_options == tb_g.turn_clarify_options == {"AGENT-T01", "AGENT-T02"}
