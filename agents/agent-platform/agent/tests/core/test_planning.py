"""Unit tests for the shared request planner core (no network, no real LLM)."""
import pytest

from agent_core.planning.spec import PlannerSpec
from agent_core.planning.todo import (Part, parse_parts, render_pending,
                                      skip_unresolved, to_records, from_records)

SPEC = PlannerSpec(read_tools=frozenset({"search_machines"}),
                   write_kinds=frozenset({"record_calibration"}),
                   gate=lambda t: " và " in t)


def test_unknown_read_tool_rejected():
    payload = {"parts": [{"id": 1, "type": "read", "tool": "drop_table", "args": {}}]}
    with pytest.raises(Exception):
        parse_parts(payload, SPEC)


def test_unknown_write_kind_rejected():
    payload = {"parts": [{"id": 1, "type": "write", "kind": "delete_all", "target": "x"}]}
    with pytest.raises(Exception):
        parse_parts(payload, SPEC)


def test_over_max_parts_rejected():
    payload = {"parts": [{"id": i, "type": "read", "tool": "search_machines", "args": {}}
                         for i in range(5)]}
    with pytest.raises(Exception):
        parse_parts(payload, SPEC)


def test_duplicate_ids_dropped():
    payload = {"parts": [
        {"id": 1, "type": "read", "tool": "search_machines", "args": {}},
        {"id": 1, "type": "read", "tool": "search_machines", "args": {}}]}
    assert len(parse_parts(payload, SPEC)) == 1


def test_read_only_spec_rejects_write_part():
    ro = PlannerSpec(read_tools=frozenset({"search_machines"}),
                     write_kinds=frozenset(), gate=lambda t: True)
    with pytest.raises(Exception):
        parse_parts({"parts": [{"id": 1, "type": "write", "kind": "record_calibration",
                                "target": "x"}]}, ro)


def test_todo_records_roundtrip():
    parts = [Part(id=1, type="read", tool="search_machines", args={"department": "MSAP"})]
    assert from_records(to_records(parts)) == parts


def test_render_pending_shows_only_pending():
    parts = [Part(id=1, type="read", tool="search_machines", status="pending"),
             Part(id=2, type="write", kind="record_calibration", status="skipped")]
    assert "1" in render_pending(parts) and "2" not in render_pending(parts)


def test_skip_unresolved():
    parts = [Part(id=2, type="write", kind="record_calibration", status="pending")]
    assert skip_unresolved(parts, 2)[0].status == "skipped"


def test_reset_turn_preserves_todo():
    from domain.msm.graph.nodes import _reset_turn
    assert "todo" not in _reset_turn()


def test_clear_todo():
    from agent_core.planning.todo import Part, clear_todo, to_records
    state = {"todo": to_records([Part(id=1, type="read")])}
    assert clear_todo(state)["todo"] == []


def test_apply_read_results_skips_on_zero_matches():
    from agent_core.planning.todo import Part, apply_read_results
    sp = PlannerSpec(read_tools=frozenset({"search_machines"}), write_kinds=frozenset(),
                     gate=lambda t: True, resolve_target=lambda target, results: None)
    parts = [Part(id=2, type="write", kind="record_calibration", target="most urgent", depends_on=[1])]
    assert apply_read_results(parts, [], sp)[0].status == "skipped"


def test_attribute_pending_marks_done():
    from agent_core.planning.todo import Part, attribute_pending
    parts = [Part(id=2, type="write", kind="record_calibration", target="May11")]
    pending = {"a1": {"kind": "record_calibration", "machine_id": "May11"}}
    assert attribute_pending(parts, pending)[0].status == "done"


def test_all_terminal():
    from agent_core.planning.todo import Part, all_terminal
    assert all_terminal([Part(id=1, type="read", status="done"),
                         Part(id=2, type="read", status="skipped")])
    assert not all_terminal([Part(id=1, type="read", status="pending")])


def test_invalid_payload_falls_back():
    from agent_core.planning.nodes import make_decompose_node
    sp = PlannerSpec(read_tools=frozenset(), write_kinds=frozenset(), gate=lambda t: True)
    def fake_llm(messages):
        return {"parts": [{"id": 1, "type": "write", "kind": "bogus", "target": "x"}]}
    node = make_decompose_node(sp, fake_llm)
    assert node({"input": {"text": "bất kỳ"}}) == {}
