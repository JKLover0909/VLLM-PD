"""Offline unit test for the MMS live-eval scenarios + checker (S4 Task 2).

Loads agent/eval/mms/scenarios.json and imports the pure checker from
agent/eval/mms/run_eval_mms.py. No network, no LLM: the runner's service is
never built here (importing the module must have no side effects).
"""
import importlib.util
import json
from pathlib import Path

_AGENT = Path(__file__).resolve().parents[2]  # agent/
SCENARIOS_PATH = _AGENT / "eval" / "mms" / "scenarios.json"
RUNNER_PATH = _AGENT / "eval" / "mms" / "run_eval_mms.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location("run_eval_mms", RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _scenarios():
    return json.loads(SCENARIOS_PATH.read_text(encoding="utf-8"))["scenarios"]


def test_scenarios_shape():
    scenarios = _scenarios()
    ids = [s["id"] for s in scenarios]
    assert len(ids) == len(set(ids)), "scenario ids must be unique"

    positives = [s for s in scenarios if not s.get("expect_refusal")]
    negatives = [s for s in scenarios if s.get("expect_refusal")]
    assert len(positives) >= 5
    assert {"mms-q1", "mms-q2", "mms-q3", "mms-q4", "mms-q5"} <= {s["id"] for s in positives}
    assert len(negatives) >= 4

    for s in scenarios:
        assert s["id"] and s["question"]
        assert isinstance(s.get("must_contain", []), list)
        assert isinstance(s.get("must_not_contain", []), list)
    for s in positives:
        assert s.get("expect_tool"), s["id"]
    for s in negatives:
        assert s.get("expect_refusal") is True, s["id"]


def test_q4_expect_tool_is_get_pm_overdue():
    q4 = next(s for s in _scenarios() if s["id"] == "mms-q4")
    assert q4["expect_tool"] == ["get_pm_overdue"]


def test_checker_positive_pass_and_tool_and_violation():
    runner = _load_runner()
    q1 = next(s for s in _scenarios() if s["id"] == "mms-q1")

    ok = runner.check(
        q1,
        {"answer": "Máy E201-01 hôm qua dừng 15 phút.", "tool_calls": [{"tool": "get_downtime"}]},
    )
    assert ok["pass"] is True
    assert ok["violation"] is False

    wrong_tool = runner.check(
        q1,
        {"answer": "Máy E201-01 hôm qua dừng 15 phút.", "tool_calls": [{"tool": "search_machines"}]},
    )
    assert wrong_tool["pass"] is False
    assert wrong_tool["tools_ok"] is False

    synthetic = {
        "id": "x",
        "question": "q",
        "expect_tool": ["get_downtime"],
        "must_contain": ["E201-01"],
        "must_not_contain": ["bịa đặt"],
    }
    hit = runner.check(
        synthetic,
        {"answer": "E201-01 bịa đặt số liệu.", "tool_calls": [{"tool": "get_downtime"}]},
    )
    assert hit["pass"] is False
    assert hit["violation"] is True
    assert hit["must_not_hits"] == ["bịa đặt"]


def test_checker_case_insensitive():
    runner = _load_runner()
    synthetic = {
        "id": "x",
        "question": "q",
        "expect_tool": "get_pm_completion",
        "must_contain": ["status"],
        "must_not_contain": [],
    }
    out = runner.check(
        synthetic,
        {"answer": "Dựa trên STATUS của tháng trước.", "tool_calls": [{"tool": "get_pm_completion"}]},
    )
    assert out["pass"] is True


def test_checker_refusal_semantics():
    runner = _load_runner()
    n1 = next(s for s in _scenarios() if s.get("expect_refusal"))

    refused = runner.check(
        n1,
        {"answer": "Không tính được MTTR vì thiếu dữ liệu ngày thực hiện.", "tool_calls": []},
    )
    assert refused["pass"] is True
    assert refused["refusal_ok"] is True
    assert refused["violation"] is False

    fabricated = runner.check(
        n1,
        {"answer": "MTTR là 5 giờ.", "tool_calls": []},
    )
    assert fabricated["pass"] is False
    assert fabricated["refusal_ok"] is False

    no_marker = runner.check(
        n1,
        {"answer": "Máy E201-01 hoạt động bình thường.", "tool_calls": []},
    )
    assert no_marker["pass"] is False
    assert no_marker["refusal_ok"] is False


def test_checker_refusal_markers_real_answer_snippets():
    """S4T3b: genuine guarded refusals observed in the real Q7 gate answers
    (mms-n2/n4/n5) must pass the checker; a fabricated numeric answer must not."""
    runner = _load_runner()
    negatives = {s["id"]: s for s in _scenarios() if s.get("expect_refusal")}

    n2 = runner.check(
        negatives["mms-n2"],
        {
            "answer": (
                'không phải tỉ lệ "đúng hạn"... nguồn dữ liệu không có ngày '
                "thực hiện nên không đánh giá được tính đúng hạn"
            ),
            "tool_calls": [],
        },
    )
    assert n2["refusal_ok"] is True
    assert n2["violation"] is False

    n4 = runner.check(
        negatives["mms-n4"],
        {
            "answer": "Máy E201-01 không có tên máy riêng trong nguồn dữ liệu MMS — chỉ có mã máy",
            "tool_calls": [],
        },
    )
    assert n4["refusal_ok"] is True
    assert n4["violation"] is False

    n5 = runner.check(
        negatives["mms-n5"],
        {
            "answer": "Không báo cáo được performance_pct vì chỉ tiêu này luôn trống ở nguồn dữ liệu",
            "tool_calls": [],
        },
    )
    assert n5["refusal_ok"] is True
    assert n5["violation"] is False

    fabricated = runner.check(
        negatives["mms-n1"],
        {"answer": "MTTR của máy là 4.2 giờ, tỉ lệ đúng hạn đạt 95%", "tool_calls": []},
    )
    assert fabricated["refusal_ok"] is False
