"""Unit tests for the local-modes benchmark dataset and scorer."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.run_local_modes_benchmark import (
    classify_language_quality,
    score_case,
    summarize_results,
)

DATASET_PATH = Path(__file__).resolve().parents[1] / "eval" / "benchmark_local_modes.json"
ALLOWED_MODES = {"mkac", "mes", "wms", "research"}


def test_benchmark_dataset_schema_and_coverage():
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    cases = data["cases"]
    assert len(cases) >= 35
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids)), "case IDs must be unique"
    modes = {c["mode"] for c in cases}
    assert modes == ALLOWED_MODES
    categories = {c["category"] for c in cases}
    assert {
        "mkac_rag_vi",
        "mkac_rag_ja",
        "hr_structured",
        "mes_deterministic",
        "mes_sql_agent",
        "mes_ja",
        "wms_deterministic",
        "wms_sql_agent",
        "research_rag_vi",
        "research_rag_ja",
        "abstention",
    } <= categories
    for case in cases:
        assert case["question"].strip()
        assert case["ui_language"] in {"vi", "ja"}
        if case["mode"] == "research":
            assert case.get("research_topic")


def test_score_case_checks_digits_sources_abstention_and_japanese():
    rag_case = {
        "id": "T1",
        "must_contain_all": ["40", "200"],
        "must_contain_any_groups": [["giờ"]],
        "require_sources": True,
    }
    ok = score_case(
        rag_case,
        {"answer": "Tối đa 40 giờ/tháng và 200 giờ/năm.", "sources": [{"file": "a.pdf"}]},
    )
    assert ok["passed"] is True

    # 1400 must not falsely satisfy bare numeric token "40".
    bad_num = score_case(
        rag_case,
        {"answer": "Tối đa 1400 giờ và 200 giờ.", "sources": [{"file": "a.pdf"}]},
    )
    assert "missing:40" in bad_num["failures"]

    no_src = score_case(
        rag_case,
        {"answer": "Tối đa 40 giờ và 200 giờ.", "sources": []},
    )
    assert "missing_sources" in no_src["failures"]

    abs_case = {"id": "T2", "must_abstain": True}
    assert score_case(abs_case, {"answer": "Chưa tìm thấy thông tin phù hợp."})["passed"]
    assert score_case(abs_case, {"answer": "Tôi chưa thể trả lời KPI hạn dùng vì chưa có nguồn dữ liệu."})["passed"]
    assert score_case(abs_case, {"answer": "Trong quy định hiện hành không có bất kỳ điều khoản cụ thể nào."})["passed"]
    assert not score_case(abs_case, {"answer": "Mức thưởng là 3 tháng lương."})["passed"]

    ja_case = {
        "id": "T3",
        "must_contain_all": ["40"],
        "require_japanese": True,
    }
    cn_drift = score_case(
        ja_case,
        {"answer": "以下是關於加班時間規定的完整說明，每月最多40小時，每年最多兩百小時。"},
    )
    assert not cn_drift["passed"]
    assert "chinese_drift" in cn_drift["failures"]

    ja_ok = score_case(ja_case, {"answer": "残業時間は月40時間までです。"})
    assert ja_ok["passed"]

    think_leak = score_case(ja_case, {"answer": "<think>plan</think>残業時間は月40時間です。"})
    assert not think_leak["passed"]
    assert "think_tag_leak" in think_leak["failures"]


def test_classify_language_quality_flags_ja_meta_leak():
    info = classify_language_quality(
        "ユーザーは日本語で質問しているため、日本語で回答します。残業は40時間です。"
    )
    assert info["has_kana"] is True
    assert info["ja_meta_leak"] is True


def test_summarize_results_aggregates_by_category():
    records = [
        {
            "case": {"id": "A", "category": "mes_sql_agent"},
            "outcome": {"total_ms": 1000.0, "error": "", "shortcut_detected": False},
            "score": {
                "passed": True,
                "failures": [],
                "chinese_drift": False,
                "ja_meta_leak": False,
                "think_tag_leak": False,
            },
        },
        {
            "case": {"id": "B", "category": "mes_sql_agent"},
            "outcome": {"total_ms": 3000.0, "error": "", "shortcut_detected": False},
            "score": {
                "passed": False,
                "failures": ["missing:288"],
                "chinese_drift": False,
                "ja_meta_leak": False,
                "think_tag_leak": False,
            },
        },
    ]
    s = summarize_results(records)
    assert s["passed"] == 1 and s["total"] == 2
    assert s["latency_ms"]["median"] == 2000.0
    assert s["by_category"]["mes_sql_agent"]["passed"] == 1
