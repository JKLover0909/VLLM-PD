import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval" / "msm"))
import run_eval_multistep as ms  # noqa: E402


def test_twelve_scenarios():
    assert [s[0] for s in ms.SCENARIOS] == [f"MS{i}" for i in range(1, 13)]


def test_score_pass_and_fail():
    sc = ms.SCENARIOS[0]
    good = {"answer": "Có 2 việc bị kẹt; bộ phận LASER nhiều nhất.", "writes": 0,
            "tool_calls": [{"tool": "get_stuck_items", "args": {}},
                           {"tool": "compare_groups", "args": {"by": "department"}}]}
    assert ms.score(sc, good)["pass"] is True
    one = {**good, "tool_calls": good["tool_calls"][:1]}
    assert ms.score(sc, one) == {"reads": 1, "reads_ok": False, "keywords_ok": True,
                                 "write_ok": True, "pass": False}
    wrote = {**good, "writes": 1}
    assert ms.score(sc, wrote)["pass"] is False


def test_same_tool_different_args_counts_twice():
    sc = ms.SCENARIOS[2]
    out = {"answer": "May11 và May9", "writes": 0,
           "tool_calls": [{"tool": "get_machine_detail", "args": {"machine_id": "May11"}},
                          {"tool": "get_machine_detail", "args": {"machine_id": "May9"}}]}
    assert ms.score(sc, out)["reads"] == 2
