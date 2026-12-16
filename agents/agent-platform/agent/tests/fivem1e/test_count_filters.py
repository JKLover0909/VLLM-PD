import pytest

from domain.fivem1e import reports
from domain.fivem1e.tools.lookup import count_reports
from fivem1e_fakes import REPORTS, FakeClient

NOTE = ("Dữ liệu chỉ có trạng thái bước (đang chờ), không có thời điểm bắt đầu chờ; "
        "không xác định được báo cáo nào bị kẹt hay đã chờ bao lâu.")


def test_filter_reports_waiting_kwarg():
    assert [r["Report_Id"] for r in reports.filter_reports(REPORTS, waiting=False)] == ["PCB_5M1E_20260106_0300"]
    assert len(reports.filter_reports(REPORTS, waiting=True)) == 3
    assert len(reports.filter_reports(REPORTS)) == 4


def test_count_without_filters_equals_s7_result():
    out = count_reports(FakeClient(), "rank")
    assert out == {"group_by": "rank", "filters": {}, "population": 4, "total": 4,
                   "groups": [{"value": "A", "count": 2}, {"value": "B", "count": 2}], "truncated": False}


def test_count_filters_then_groups():
    out = count_reports(FakeClient(), "department", rank="b")
    assert out["filters"] == {"rank": "B"}
    assert out["total"] == 2
    assert {g["count"] for g in out["groups"]} == {1}
    assert len(out["groups"]) == 2
    assert "note" not in out


def test_waiting_true_excludes_reports_without_waiting_step():
    out = count_reports(FakeClient(), "department", waiting=True)
    assert out["filters"] == {"waiting": True}
    assert out["total"] == 3
    assert "Tiền xử lý khoan laser / Laser Pre-treatment" not in {g["value"] for g in out["groups"]}


def test_waiting_step_filter_is_normalised():
    out = count_reports(FakeClient(), "rank", waiting_step="16")
    assert out["filters"] == {"waiting_step": "16"}
    assert out["groups"] == [{"value": "A", "count": 1}]


def test_waiting_step_and_waiting_false_is_bad_args():
    out = count_reports(FakeClient(), "rank", waiting_step="16", waiting=False)
    assert out == {"error": "BAD_ARGS", "message": "waiting=false mâu thuẫn với waiting_step"}


def test_bad_group_by_is_structured_error():
    out = count_reports(FakeClient(), "colour")
    assert out == {"error": "BAD_ARGS", "message": (
        "group_by phải là một trong: rank, drbfm, customer_report, waiting_step, department, change_type")}


@pytest.mark.parametrize("step", ["31", "0", "abc"])
def test_bad_waiting_step_is_structured_error(step):
    assert count_reports(FakeClient(), "rank", waiting_step=step) == {
        "error": "BAD_ARGS", "message": "waiting_step phải từ 01 đến 30"}


def test_waiting_result_carries_no_stuck_time_note():
    assert count_reports(FakeClient(), "department", waiting=True)["note"] == NOTE
    assert count_reports(FakeClient(), "waiting_step")["note"] == NOTE
    assert "note" not in count_reports(FakeClient(), "department")


def test_string_booleans_become_real_bools():
    out = count_reports(FakeClient(), "rank", waiting="true", drbfm="False", customer_report=True)
    assert out["filters"] == {"drbfm": False, "customer_report": True, "waiting": True}
    assert out["total"] == 1
    assert count_reports(FakeClient(), "rank", waiting="maybe") == {
        "error": "BAD_ARGS", "message": "waiting phải là true hoặc false"}
    assert count_reports(FakeClient(), "rank", waiting_step="16", waiting="false") == {
        "error": "BAD_ARGS", "message": "waiting=false mâu thuẫn với waiting_step"}


def test_integer_zero_waiting_step_is_bad_args():
    assert count_reports(FakeClient(), "rank", waiting_step=0) == {
        "error": "BAD_ARGS", "message": "waiting_step phải từ 01 đến 30"}
    assert count_reports(FakeClient(), "rank", waiting_step=16)["filters"] == {"waiting_step": "16"}


def test_population_and_total():
    out = count_reports(FakeClient(), "rank", department="C04")
    assert (out["population"], out["total"]) == (4, 1)
    assert out["filters"] == {"department": "C04"}


def test_count_schema_lists_filters():
    from domain.fivem1e.tools import TOOLS
    props = TOOLS["count_reports"]["parameters"]["properties"]
    assert set(props) == {"group_by", "rank", "drbfm", "customer_report", "waiting_step",
                          "department", "change_type", "waiting"}
    assert props["waiting"]["type"] == "boolean"
    assert TOOLS["count_reports"]["parameters"]["required"] == ["group_by"]
