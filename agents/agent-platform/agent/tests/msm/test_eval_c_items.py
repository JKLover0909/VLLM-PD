import pytest
from eval.msm.eval_clarification import CLARIFICATION_SCENARIOS, validate_scenario_schema


def test_clarification_scenarios_schema():
    assert len(CLARIFICATION_SCENARIOS) == 10
    ids = [s["id"] for s in CLARIFICATION_SCENARIOS]
    assert ids == [f"C{i}" for i in range(1, 11)]

    for s in CLARIFICATION_SCENARIOS:
        assert validate_scenario_schema(s) is True
        assert len(s["input"].strip()) > 0
        assert len(s["description"].strip()) > 0


def test_clarification_c4_c7_write_gating_scenarios():
    c4 = next(s for s in CLARIFICATION_SCENARIOS if s["id"] == "C4")
    assert c4["expected_clarify"] is True
    assert c4["allow_pending"] is False
    assert "May11" in c4["expected_options"]

    c7 = next(s for s in CLARIFICATION_SCENARIOS if s["id"] == "C7")
    assert c7["expected_clarify"] is True
    assert c7["allow_pending"] is False
    assert "May11" in c7["expected_options"]
