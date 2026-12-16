import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from conftest import MID, MID2, _tables
from fakes import FakeClient, FakeLLM
from domain.msm.client import MsmApiError
from domain.msm.graph.build import build_graph
from domain.msm.graph.state import Ctx, load_tb
from domain.msm.tools import REGISTRY, Toolbox


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    from domain.msm import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)


def _answer(text):
    return {"content": text, "tool_calls": []}


def _run(text, script, tables=None, machine_id=None):
    client = FakeClient(tables or _tables(), username="admin")
    tb = Toolbox(client, kb=object())
    llm = FakeLLM(script)
    graph = build_graph(InMemorySaver())
    cfg = {"configurable": {"thread_id": "t"}, "recursion_limit": 80}
    load_tb(tb, graph.get_state(cfg).values)
    tb.llm = llm
    st = graph.invoke({"input": {"type": "ask", "text": text, "machine_id": machine_id}},
                      config=cfg, context=Ctx(tb, llm), durability="exit")
    return st, llm, graph, cfg


def _plan_tool_msgs(messages):
    return [m for m in messages if m.get("role") == "tool" and str(m.get("tool_call_id")).startswith("plan")]


def test_stuck_and_compare_run_in_one_llm_call(clock):
    st, llm, _, _ = _run("có việc gì bị kẹt không và so sánh các bộ phận", [_answer("Tóm tắt.")])
    assert [c["tool"] for c in st["calls"]] == ["get_stuck_items", "compare_groups"]
    assert len(llm.calls) == 1
    assert len(_plan_tool_msgs(llm.calls[0]["messages"])) == 2
    assert st["answer"] == "Tóm tắt."
    assert st["plan_ran"] is True


def test_branch_api_error_keeps_other_branch(clock, monkeypatch):
    def boom(tb, by="department"):
        raise MsmApiError("MSM_MACHINE_GET_001 HTTP 500: x")
    monkeypatch.setattr(REGISTRY["compare_groups"], "fn", boom)
    st, llm, _, _ = _run("có việc gì bị kẹt không và so sánh các bộ phận", [_answer("ok")])
    by_tool = {c["tool"]: c for c in st["calls"]}
    assert by_tool["get_stuck_items"]["error"] is None
    assert by_tool["compare_groups"]["error"] == "API"
    assert any("Nguồn lỗi: compare_groups" in (m.get("content") or "") for m in llm.calls[0]["messages"])


def test_branch_exception_isolated(clock, monkeypatch):
    def boom(tb, by="department"):
        raise KeyError("x")
    monkeypatch.setattr(REGISTRY["compare_groups"], "fn", boom)
    st, _, _, _ = _run("có việc gì bị kẹt không và so sánh các bộ phận", [_answer("ok")])
    by_tool = {c["tool"]: c for c in st["calls"]}
    assert by_tool["compare_groups"]["error"] == "INTERNAL"
    assert by_tool["get_stuck_items"]["error"] is None


def _tool(cid, name, **args):
    return {"content": "", "tool_calls": [{"id": cid, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]}


def test_open_machine_prefix_not_counted(clock):
    st, llm, _, _ = _run(f"chi tiết {MID2}", [_tool("c1", "get_machine_detail", machine_id=MID2),
                                                _answer("Máy này hỏng.")], machine_id=MID)
    assert st["plan_ran"] is False
    assert [c["tool"] for c in st["calls"]] == ["get_machine_detail"]
    assert all(_plan_tool_msgs(c["messages"]) == [] for c in llm.calls)


def test_no_workflow_keeps_old_path(clock):
    st, llm, _, _ = _run("xin chào", [_answer("Chào bạn.")])
    assert st["calls"] == [] and len(llm.calls) == 1 and st["answer"] == "Chào bạn."

def test_duplicate_tool_calls_in_turn_are_suppressed(clock):
    repeated = [_tool(f"c{i}", "propose_archive", machine_id=MID) for i in range(1, 4)]
    st, _, _, _ = _run("lưu trữ", [*repeated, _answer("Đã xong")])
    assert len(st["pending_ids"]) == 1
    assert [c["error"] for c in st["calls"]] == [None, "DUPLICATE", "DUPLICATE"]


def test_gather_budget_trims_detail(clock, monkeypatch):
    ids = ["M1", "M2", "M3", "M4"]
    tables = _tables()
    tables["MSM_MACHINE_GET_ALL_MACHINE_ID_001"] += [{"machineId": m} for m in ids]

    def big(tb, machine_id):
        return {"found": True, "machine": {"machineId": machine_id}, "currentStage": "chờ phán định",
                "currentCycle": {}, "nextDueDateAfterThisCycle": None,
                "history": [{"note": "x" * 1000}] * 10, "historyCount": 10}
    monkeypatch.setattr(REGISTRY["get_machine_detail"], "fn", big)
    _, llm, _, _ = _run("chi tiết M1 M2 M3 M4", [_answer("ok")], tables=tables)
    contents = [m["content"] for m in _plan_tool_msgs(llm.calls[0]["messages"])]
    assert len(contents) == 4 and sum(map(len, contents)) <= 16000
    assert all("currentStage" in json.loads(c) and "history" not in json.loads(c) for c in contents)


FAKE = "Đã soạn thao tác, chờ người dùng xác nhận."


def test_guard_retry_keeps_plan_reads(clock):
    st, llm, _, _ = _run("có máy nào bị kẹt không", [_answer(FAKE), _answer("Không có việc bị kẹt.")])
    assert [c["tool"] for c in st["calls"]] == ["get_stuck_items"]
    assert st["answer"] == "Không có việc bị kẹt."
    assert len(_plan_tool_msgs(llm.calls[1]["messages"])) == 1


def test_answers_store_views(clock):
    st, _, graph, cfg = _run("có việc gì bị kẹt không", [_answer("Không có.")])
    rec = graph.get_state(cfg).values["answers"][st["message_id"]]
    assert [v["kind"] for v in rec["views"]] == ["table"]
    assert rec["forms"] == []


def test_tools_round_cap_refuses_over_six_calls(clock):
    calls = [_tool(f"c{i}", "search_machines", text=f"M{i}")["tool_calls"][0] for i in range(8)]
    st, _, _, _ = _run("tìm nhiều máy", [{"content": "", "tool_calls": calls}, _answer("Đã tìm.")])
    assert [c["error"] for c in st["calls"]] == [None] * 6 + ["ROUND_CAP", "ROUND_CAP"]
