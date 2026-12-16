import pytest
from agent_core.planning.spec import PlannerSpec
from domain.msm.planner import SPEC
from domain.msm.graph.build import build_graph

def test_gate_fires_on_meibook_sentence():
    # "ghi" starts a new sentence after "?" — no conjunction needed (design R8)
    assert SPEC.gate("Bộ phận MSAP có thiết bị nào đến hạn tháng này? Ghi hiệu chuẩn cho máy gấp nhất")

def test_gate_fires_on_boundary_without_conjunction():
    assert SPEC.gate("Xem danh sách máy.\nGhi hiệu chuẩn cho May11")

def test_gate_false_on_single_request():
    assert not SPEC.gate("Tình hình thiết bị đo hôm nay thế nào?")

def test_resolve_target_unique():
    assert SPEC.resolve_target("máy đó", [{"out": {"machines": [{"machineId": "May11"}]}}]) == "May11"

def test_resolve_target_zero():
    assert SPEC.resolve_target("máy đó", [{"out": {"machines": []}}]) is None

def test_resolve_target_ambiguous():
    out = {"machines": [{"machineId": "May11"}, {"machineId": "May12"}]}
    assert SPEC.resolve_target("máy đó", [{"out": out}]) is None

def test_resolve_target_most_urgent():
    out = {"machines": [{"machineId": "May11"}, {"machineId": "May12"}]}
    assert SPEC.resolve_target("máy gấp nhất", [{"out": out}]) == "May11"

def test_decompose_node_runs_after_plan():
    # graph node order: plan -> decompose -> conditional
    src = open("domain/msm/graph/build.py", encoding="utf-8").read()
    assert src.index('builder.add_node("plan"') < src.index('builder.add_node("decompose"')
    assert src.index('builder.add_edge("plan", "decompose")') < src.index('builder.add_conditional_edges("decompose"')

def test_pending_parts_survive_confirm_turn():
    from domain.msm.graph.state import State
    assert "todo" in State.__annotations__
    from domain.msm.graph.nodes import _reset_turn
    assert "todo" not in _reset_turn()

def test_multi_write_opens_one_card():
    from agent_core.planning.todo import Part, render_pending
    parts = [Part(id=1, type="write", kind="judge", target="May11"),
             Part(id=2, type="write", kind="archive", target="May12")]
    out = render_pending(parts)
    assert "1" in out and "2" in out  # both listed as pending, not opened at once

def test_dependent_write_skipped_on_empty_read():
    from agent_core.planning.todo import Part, render_pending, skip_unresolved
    parts = [Part(id=1, type="read", tool="search_machines"),
             Part(id=2, type="write", kind="record_calibration", depends_on=[1])]
    out = skip_unresolved(parts, 2)
    assert out[1].status == "skipped"
    assert "skipped" in render_pending(out)   # explanation reaches the answer note

def test_cancelled_part_not_reopened():
    from agent_core.planning.todo import Part, render_pending
    parts = [Part(id=1, type="write", kind="judge", status="skipped"),
             Part(id=2, type="write", kind="archive", status="pending")]
    assert "1" not in render_pending(parts) and "2" in render_pending(parts)

def test_single_request_no_extra_call():
    calls = []
    def fake_llm(messages):
        calls.append(messages)
        return {"parts": []}
    from agent_core.planning.nodes import make_decompose_node
    node = make_decompose_node(PlannerSpec(read_tools=frozenset(), write_kinds=frozenset(),
                                          gate=lambda t: False), fake_llm)
    assert node({"input": {"text": "xin chào"}}) == {}
    assert calls == []

def test_outcomes_node_skips_dependent_write():
    from agent_core.planning.todo import Part, to_records
    from domain.msm.graph import nodes
    st = {"todo": to_records([
              Part(id=1, type="read", tool="search_machines"),
              Part(id=2, type="write", kind="record_calibration", depends_on=[1])]),
          "reads": []}
    out = nodes.outcomes(st, None)
    assert out["todo"][1]["status"] == "skipped"

def test_outcomes_clears_todo_when_all_terminal():
    from agent_core.planning.todo import Part, to_records
    from domain.msm.graph import nodes
    st = {"todo": to_records([Part(id=1, type="read", status="done"),
                              Part(id=2, type="write", status="skipped")])}
    assert nodes.outcomes(st, None)["todo"] == []

def test_continuation_path_exists():
    src = open("domain/msm/graph/build.py", encoding="utf-8").read()
    assert 'builder.add_node("continue_pending"' in src
    assert 'builder.add_edge("execute", "continue_pending")' in src

def test_service_reset_clears_todo():
    """A new conversation must not inherit pending parts from the previous one."""
    src = open("domain/msm/service.py", encoding="utf-8").read()
    assert '"todo": []' in src.split("def _reset_locked", 1)[1].split("return", 1)[0]
