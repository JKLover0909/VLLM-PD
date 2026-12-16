"""B2: compare_reports tool and narrow comparison routes."""
import pytest

from domain.fivem1e import reports
from domain.fivem1e.intents import plan_tool_calls
from domain.fivem1e.tools.lookup import COMPARE_LIMIT_NOTE, compare_reports
from fivem1e_fakes import REPORTS, FakeClient

ID1 = "PCB_5M1E_20251216_0119"
ID2 = "PCB_5M1E_20260106_0200"


def test_compare_facts_two_reports():
    out = reports.compare_facts([REPORTS[0], REPORTS[1]])
    assert len(out["reports"]) == 2
    assert out["step_diff"]["common_done_count"] == 10
    assert out["step_diff"]["only_done_by_report"][ID1] == ["11", "12", "13", "14", "15"]
    assert out["step_diff"]["only_done_by_report"][ID2] == []
    assert all("pic_email_ext" not in r for r in out["reports"])


def test_compare_two_by_ids_and_manage_code():
    out = compare_reports(FakeClient(), report_ids=f"HB-C04-2512-01, {ID2}")
    llm = out.pop("_llm")
    assert out["found"] is True and out["compared"] == 2
    assert [r["report_id"] for r in out["reports"]] == [ID1, ID2]
    assert llm == out and "_view" not in out


def test_compare_newest_by_rank_and_cap():
    out = compare_reports(FakeClient(), limit=6)
    out.pop("_llm")
    assert out["compared"] == 4
    assert out["requested"] == 6
    assert out["limit_note"] == COMPARE_LIMIT_NOTE.format(n=6)
    assert out["reports"][0]["report_id"] == "PCB_5M1E_20260107_0400"


def test_compare_reports_requires_two_to_four():
    assert compare_reports(FakeClient(), report_ids=ID1)["error"] == "BAD_ARGS"
    assert compare_reports(FakeClient(), limit=1)["error"] == "BAD_ARGS"
    assert compare_reports(FakeClient(), limit="abc")["error"] == "BAD_ARGS"
    assert compare_reports(FakeClient(), report_ids="A,B,C,D,E")["error"] == "BAD_ARGS"


def test_compare_reports_rejects_mixed_args():
    assert compare_reports(FakeClient(), report_ids=f"{ID1}, {ID2}", rank="A")["error"] == "BAD_ARGS"


def test_compare_reports_missing_id_returns_not_found():
    out = compare_reports(FakeClient(), report_ids=f"{ID1}, HB-X99-0000-00")
    assert out["found"] is False and out["missing"] == ["HB-X99-0000-00"] and "_llm" not in out


@pytest.mark.parametrize("question, entities, args", [
    ("So sánh báo cáo HB-C04-2512-01 và HB-C01-2512-02", [], {"report_ids": "HB-C04-2512-01, HB-C01-2512-02"}),
    ("So sánh hai báo cáo mới nhất của bộ phận C04", [], {"department": "C04", "limit": 2}),
    ("So sánh tiến độ giữa báo cáo PCB_5M1E_20251216_0119 và PCB_5M1E_20251222_0149", [],
     {"report_ids": "PCB_5M1E_20251216_0119, PCB_5M1E_20251222_0149"}),
    ("So sánh 3 báo cáo hạng A mới nhất", [], {"rank": "A", "limit": 3}),
    ("So sánh 6 báo cáo mới nhất", [], {"limit": 4}),
])
def test_route_compare(question, entities, args):
    assert plan_tool_calls(question, entities) == [{"tool": "compare_reports", "args": args}]


@pytest.mark.parametrize("question, entities", [
    ("So sánh 2 báo cáo đó", []),
    ("So sánh 2 báo cáo đó", [ID1]),
    ("So sánh báo cáo HB-C04-2512-01", []),
    ("So sánh 2 báo cáo hạng A và hạng B mới nhất", []),
    ("So sánh 2 báo cáo tháng 11 mới nhất", []),
])
def test_route_compare_refuses(question, entities):
    assert plan_tool_calls(question, entities) == []


def test_old_routes_unchanged_by_compare():
    assert plan_tool_calls("Tóm tắt báo cáo HB-C04-2512-01", []) == [
        {"tool": "summarize_report", "args": {"report_id": "HB-C04-2512-01"}}
    ]
