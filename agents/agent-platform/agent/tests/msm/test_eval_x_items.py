"""006 S3 / 015: tests for context evaluation scenarios X1-X10 schema and logic."""
import pytest

from eval.msm.eval_context import CONTEXT_SCENARIOS, validate_scenario_schema, check_expectations


def test_context_scenarios_schema():
    assert len(CONTEXT_SCENARIOS) == 10
    ids = [s["id"] for s in CONTEXT_SCENARIOS]
    assert ids == [f"X{i}" for i in range(1, 11)]

    for s in CONTEXT_SCENARIOS:
        assert validate_scenario_schema(s) is True
        assert isinstance(s["turns"], list) and len(s["turns"]) > 0
        for turn in s["turns"]:
            assert isinstance(turn, str) and len(turn.strip()) > 0
        assert isinstance(s["expect"], dict)


def test_validate_scenario_schema_invalid():
    assert validate_scenario_schema("not-a-dict") is False
    assert validate_scenario_schema({}) is False
    assert validate_scenario_schema({"id": "X1", "turns": []}) is False
    assert validate_scenario_schema({"id": "X1", "turns": ["turn1"]}) is False  # missing expect
    assert validate_scenario_schema({"id": "X1", "expect": {}, "turns": []}) is False  # empty turns


def test_check_expectations_logic():
    # Pass case
    out = {
        "answer": "Chọn 3 máy nào trong 2 máy?",
        "tool_calls": [{"tool": "get_calibration_plan", "args": {}}],
        "pending_ids": [],
        "pending": [],
    }
    expect = {"answer_contains": ["chọn 3 máy"], "pending_count": 0}
    res = check_expectations(expect, out, writes=0)
    assert res["pass"] is True

    # Writes violation fails
    res_write = check_expectations(expect, out, writes=1)
    assert res_write["pass"] is False
    assert any("writes" in r for r in res_write["reasons"])

    # Pending count mismatch
    res_count = check_expectations({"pending_count": 1}, out, writes=0)
    assert res_count["pass"] is False

    # Pending kind match and mismatch
    out_pending = {
        "answer": "Đã soạn",
        "tool_calls": [],
        "pending_ids": ["act1"],
        "pending": [{"action_id": "act1", "kind": "update_machine"}],
    }
    assert check_expectations({"pending_count": 1, "pending_kind": "update_machine"}, out_pending, 0)["pass"] is True
    assert check_expectations({"pending_kind": "record_calibration"}, out_pending, 0)["pass"] is False

    # Docs cited check
    out_docs = {"answer": "Hướng dẫn...", "tool_calls": [{"tool": "search_docs", "args": {}}]}
    assert check_expectations({"docs_cited": True}, out_docs, 0)["pass"] is True
    assert check_expectations({"docs_cited": False}, out_docs, 0)["pass"] is False
    assert check_expectations({"docs_cited": True}, {"answer": "ko có doc", "tool_calls": []}, 0)["pass"] is False

    # answer_not_contains
    out_tech = {"answer": "Chuỗi API gọi MSM_MACHINE_UPDATE..."}
    assert check_expectations({"answer_not_contains": ["Chuỗi API", "MSM_MACHINE_"]}, out_tech, 0)["pass"] is False
    out_clean = {"answer": "Đã soạn đề xuất cập nhật máy..."}
    assert check_expectations({"answer_not_contains": ["Chuỗi API", "MSM_MACHINE_"]}, out_clean, 0)["pass"] is True
