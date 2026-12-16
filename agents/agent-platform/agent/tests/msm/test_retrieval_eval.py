import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval" / "msm" / "retrieval"))
import run_retrieval_eval as rr  # noqa: E402


def hit(topic, m=3, c=1.0, d=0.0):
    return {"id": topic, "topic": topic, "matched": m, "coverage": c, "dense_score": d, "retrieval_mode": "hybrid"}


def test_wilson_upper():
    assert rr.wilson_upper(0, 24) == pytest.approx(0.138, abs=0.001)
    assert rr.wilson_upper(0, 0) == 1.0


def test_score_mode_counts():
    table = {"a": [hit("x"), hit("gold-a")],                    # gold at rank 2
             "b": [hit("gold-b", m=1, c=0.2, d=0.1)],           # found ungated, abstained gated
             "kho dầu ở đâu": [hit("y", m=1, c=0.6, d=0.37)],
             "đổi ca làm việc": [hit("z", m=3, c=0.6, d=0.6)]}
    res = rr.score_mode(lambda q: table[q], [{"q": "a", "gold": ["gold-a"]}, {"q": "b", "gold": ["gold-b"]}],
                        {"ood": ["kho dầu ở đâu", "đổi ca làm việc"]})
    assert (res["r1"], res["r3"], res["gated_r1"], res["gated_r3"]) == (1, 2, 0, 1)
    assert res["false_abstention"] == ["b"]
    assert res["negatives"]["ood"]["fp"] == ["đổi ca làm việc"] and res["negatives"]["ood"]["fpr"] == 0.5
    assert set(res["latency_ms"]) == {"p50", "p95"}
