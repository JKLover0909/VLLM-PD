"""Unit tests for the deterministic 5M1E follow-up pill builder."""
from __future__ import annotations

from domain.fivem1e.pills import build_pills


RID = "PCB_5M1E_20251216_0119"
OTHER_RID = "PCB_5M1E_20251217_0120"


def _call(tool: str, result, args=None):
    return {"tool": tool, "args": args or {}, "result": result}


def test_detail_gives_timeline_similar_codes():
    calls = [
        _call(
            "get_report_detail",
            {"report": {"report_id": RID}},
            {"report_id": RID},
        )
    ]
    assert build_pills(calls) == [
        f"Mốc thời gian báo cáo {RID}",
        f"Báo cáo tương tự {RID}",
        f"Tra cứu mã bộ phận và loại thay đổi của báo cáo {RID}",
    ]


def test_timeline_gives_detail_and_similar():
    calls = [_call("get_report_timeline", {"source": {"report_id": RID}})]
    assert build_pills(calls) == [
        f"Chi tiết báo cáo {RID}",
        f"Báo cáo tương tự {RID}",
    ]


def test_similar_uses_source_id():
    calls = [_call("find_similar_report", {"source": {"report_id": RID}})]
    assert build_pills(calls) == [
        f"Chi tiết báo cáo {RID}",
        f"Mốc thời gian báo cáo {RID}",
    ]


def test_codes_uses_result_report_id():
    calls = [_call("get_report_codes", {"report_id": RID})]
    assert build_pills(calls) == [
        f"Chi tiết báo cáo {RID}",
        f"Mốc thời gian báo cáo {RID}",
    ]


def test_search_uses_first_report_of_list():
    calls = [
        _call(
            "search_reports",
            {"reports": [{"report_id": RID}, {"report_id": OTHER_RID}]},
        )
    ]
    assert build_pills(calls) == [
        f"Chi tiết báo cáo {RID}",
        f"Mốc thời gian báo cáo {RID}",
    ]


def test_list_by_step_uses_first_report_of_list():
    calls = [
        _call(
            "list_reports_by_step",
            {"reports": [{"report_id": RID}, {"report_id": OTHER_RID}]},
        )
    ]
    assert build_pills(calls) == [
        f"Chi tiết báo cáo {RID}",
        f"Mốc thời gian báo cáo {RID}",
    ]


def test_count_gives_no_pills():
    assert build_pills([_call("count_reports", {"total": 12})]) == []


def test_error_or_not_found_gives_no_pills():
    assert build_pills([_call("get_report_detail", {"error": "boom", "report": {"report_id": RID}})]) == []
    assert build_pills([_call("get_report_detail", {"found": False, "report": {"report_id": RID}})]) == []


def test_invalid_id_gives_no_pills():
    assert build_pills([_call("get_report_detail", {"report": {"report_id": "HB-C04-2512-01"}})]) == []


def test_last_valid_call_wins():
    calls = [
        _call("search_reports", {"reports": [{"report_id": OTHER_RID}]}),
        _call("get_report_detail", {"report": {"report_id": RID}}),
    ]
    assert build_pills(calls) == [
        f"Mốc thời gian báo cáo {RID}",
        f"Báo cáo tương tự {RID}",
        f"Tra cứu mã bộ phận và loại thay đổi của báo cáo {RID}",
    ]


def test_never_more_than_three_and_no_duplicates():
    calls = [_call("get_report_detail", {"report": {"report_id": RID}}) for _ in range(5)]
    result = build_pills(calls)
    assert len(result) <= 3
    assert len(result) == len(set(result))
