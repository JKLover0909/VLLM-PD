"""S9b golden tests: pin plan_workflow and gather behaviour before routing migration."""
import datetime as dt

from domain.msm.graph import nodes
from domain.msm.graph.state import Ctx
from domain.msm.workflows import plan_workflow


def test_plan_workflow_golden_dedupe_and_slice_order():
    today = dt.date(2026, 11, 4)
    assert plan_workflow("so sánh May11 và May11", ["May11", "May11"], today=today) == [
        {"tool": "get_machine_detail", "args": {"machine_id": "May11"}}
    ]
    # linked[:4] slices before dedupe -> ["A", "A", "B", "C"] -> 3 unique details
    assert plan_workflow("so sánh A và B", ["A", "A", "B", "C", "D"], today=today) == [
        {"tool": "get_machine_detail", "args": {"machine_id": "A"}},
        {"tool": "get_machine_detail", "args": {"machine_id": "B"}},
        {"tool": "get_machine_detail", "args": {"machine_id": "C"}},
    ]


def test_plan_workflow_golden_cap_topics():
    today = dt.date(2026, 11, 4)
    # 5 topics produced -> capped at MAX_BRANCHES=4, due_within_days dropped
    assert plan_workflow(
        "tổng quan, bản tin, máy quá hạn, máy sắp đến hạn và việc bị kẹt", [], today=today
    ) == [
        {"tool": "get_stuck_items", "args": {}},
        {"tool": "get_overview", "args": {}},
        {"tool": "get_daily_digest", "args": {}},
        {"tool": "search_machines", "args": {"display_status": "Overdue"}},
    ]


def test_plan_workflow_golden_none():
    assert plan_workflow("xin chào", [], today=dt.date(2026, 11, 4)) is None


def test_gather_golden_message_shape(tb):
    runtime = type("Runtime", (), {"context": Ctx(tb=tb, llm=object())})()
    state = {
        "msgs": [{"role": "user", "content": "hi"}],
        "calls": [],
        "selected_tools": ["search_docs"],
        "reads": [
            {"i": 1, "tool": "get_overview", "args": {"b": 1, "a": "Máy"}, "out": {"error": "TIMEOUT"}},
            {"i": 0, "tool": "get_stuck_items", "args": {}, "out": {"items": []}},
        ],
    }
    res = nodes.gather(state, runtime)
    assert res["msgs"] == [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "plan0", "type": "function", "function": {"name": "get_stuck_items", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "plan0", "content": '{"items": []}'},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "plan1",
                    "type": "function",
                    "function": {"name": "get_overview", "arguments": '{"b": 1, "a": "Máy"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "plan1", "content": '{"error": "TIMEOUT"}'},
        {
            "role": "user",
            "content": "[Hệ thống] Nguồn lỗi: get_overview — nói rõ trong câu trả lời nguồn nào không lấy được.",
        },
    ]
    for m in res["msgs"]:
        if m["role"] == "tool":
            assert "name" not in m
    assert [c["origin"] for c in res["calls"]] == ["plan", "plan"]
    assert res["plan_calls"] == 2
    assert set(res["selected_tools"]) == {"search_docs", "get_stuck_items", "get_overview"}
