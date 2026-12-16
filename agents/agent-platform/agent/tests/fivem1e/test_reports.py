from domain.fivem1e import reports
from fivem1e_fakes import REPORTS


def ids(rows):
    return [r["Report_Id"] for r in rows]


def test_search_by_exact_report_id():
    rows = reports.search_reports(REPORTS, "PCB_5M1E_20251216_0119")
    assert ids(rows) == ["PCB_5M1E_20251216_0119"]


def test_search_by_exact_manage_code():
    rows = reports.search_reports(REPORTS, "HB-A01-2601-02")
    assert ids(rows) == ["PCB_5M1E_20260106_0200"]


def test_search_is_accent_insensitive():
    rows = reports.search_reports(REPORTS, "danh gia khoi dong")
    assert ids(rows) == ["PCB_5M1E_20251216_0119"]


def test_search_matches_description_and_reason():
    assert ids(reports.search_reports(REPORTS, "nha cung cap")) == ["PCB_5M1E_20260106_0200"]
    assert ids(reports.search_reports(REPORTS, "cai tien")) == [
        "PCB_5M1E_20260107_0400",
        "PCB_5M1E_20260106_0300",
    ]


def test_search_empty_keyword_returns_newest_first():
    rows = reports.search_reports(REPORTS, "")
    assert ids(rows) == [
        "PCB_5M1E_20260107_0400",
        "PCB_5M1E_20260106_0300",
        "PCB_5M1E_20260106_0200",
        "PCB_5M1E_20251216_0119",
    ]


def test_search_respects_limit():
    assert len(reports.search_reports(REPORTS, "", limit=2)) == 2


def test_filter_by_rank():
    assert ids(reports.filter_reports(REPORTS, rank="A")) == [
        "PCB_5M1E_20251216_0119",
        "PCB_5M1E_20260106_0300",
    ]


def test_filter_by_drbfm_accepts_label_and_bool():
    expected = ["PCB_5M1E_20260106_0200", "PCB_5M1E_20260106_0300"]
    assert ids(reports.filter_reports(REPORTS, drbfm="Có")) == expected
    assert ids(reports.filter_reports(REPORTS, drbfm=True)) == expected


def test_filter_by_customer_report():
    expected = ["PCB_5M1E_20251216_0119", "PCB_5M1E_20260106_0300"]
    assert ids(reports.filter_reports(REPORTS, customer_report=True)) == expected
    assert ids(reports.filter_reports(REPORTS, customer_report="1")) == expected


def test_filter_by_waiting_step():
    assert ids(reports.filter_reports(REPORTS, waiting_step="12")) == ["PCB_5M1E_20260106_0200"]
    assert ids(reports.filter_reports(REPORTS, waiting_step=16)) == ["PCB_5M1E_20251216_0119"]


def test_progress_reports_waiting_done_skipped_and_not_reached():
    p = reports.progress(REPORTS[1])
    assert p["current_step"] == "12"
    assert p["waiting_steps"] == ["12"]
    assert p["skipped_steps"] == ["11"]
    assert p["done_steps"][0] == "01"
    assert p["done_steps"][-1] == "10"
    assert len(p["done_steps"]) == 10
    assert p["not_reached_steps"][0] == "13"
    assert len(p["not_reached_steps"]) == 18
    assert p["total_steps"] == 30


def test_progress_without_waiting_step():
    p = reports.progress(REPORTS[2])
    assert p["current_step"] is None
    assert p["waiting_steps"] == []
    assert len(p["done_steps"]) == 30


def test_summarize_maps_known_labels():
    s = reports.summarize(REPORTS[0])
    assert s["report_id"] == "PCB_5M1E_20251216_0119"
    assert s["manage_code"] == "HB-C04-2512-01"
    assert s["rank"] == "A"
    assert s["drbfm"] == "Không"
    assert s["customer_report"] == "Có"
    assert s["current_step"] == "16"
    assert s["total_steps"] == 30


def test_detail_maps_known_fields_and_hides_approvers():
    d = reports.detail(REPORTS[0])
    assert "department_code" not in d
    assert "change_type_code" not in d
    assert "raw_fields" not in d
    assert d["department_name"] == "Ép / Pressing"
    assert d["change_type_name"].startswith("Thiết bị")
    assert d["note"] == "Người duyệt: Chưa có thông tin."
    assert d["progress"]["current_step"] == "16"


def test_count_by_rank():
    out = reports.count_reports(REPORTS, "rank")
    assert out["total"] == 4
    assert {g["value"]: g["count"] for g in out["groups"]} == {"A": 2, "B": 2}


def test_count_by_customer_report():
    out = reports.count_reports(REPORTS, "customer_report")
    assert {g["value"]: g["count"] for g in out["groups"]} == {"Có": 2, "Không": 2}


def test_count_by_waiting_step():
    out = reports.count_reports(REPORTS, "waiting_step")
    assert {g["value"]: g["count"] for g in out["groups"]} == {
        "12": 1,
        "16": 1,
        "20": 1,
        "Không có bước chờ": 1,
    }


def test_count_rejects_unknown_group():
    try:
        reports.count_reports(REPORTS, "unknown_field")
    except ValueError as exc:
        assert "group_by" in str(exc)
    else:
        raise AssertionError("unknown group_by must raise ValueError")


def test_filter_by_department_code_and_name():
    assert ids(reports.filter_reports(REPORTS, department="C04")) == [
        "PCB_5M1E_20251216_0119",
    ]
    assert ids(reports.filter_reports(REPORTS, department="Ép")) == [
        "PCB_5M1E_20251216_0119",
    ]


def test_filter_by_change_type_code_and_name():
    expected = ["PCB_5M1E_20251216_0119", "PCB_5M1E_20260106_0300"]
    assert ids(reports.filter_reports(REPORTS, change_type="2")) == expected
    assert ids(reports.filter_reports(REPORTS, change_type="Thiết bị")) == expected


def test_count_by_department_and_change_type():
    from domain.fivem1e import fields

    departments = reports.count_reports(REPORTS, "department")
    assert departments["total"] == 4
    c04 = next(group for group in departments["groups"] if group["value"] == "Ép / Pressing")
    assert c04["count"] == 1
    assert not any(group["value"] == "C04" for group in departments["groups"])

    changes = reports.count_reports(REPORTS, "change_type")
    assert {group["value"]: group["count"] for group in changes["groups"]} == {
        fields.change_type_name("2"): 2,
        fields.change_type_name("4"): 2,
    }
    assert not any(group["value"] in ("2", "4") for group in changes["groups"])


def test_search_by_department_name():
    assert ids(reports.search_reports(REPORTS, "Ép")) == [
        "PCB_5M1E_20251216_0119",
    ]


def test_timeline_lists_report_level_dates():
    t = reports.timeline(REPORTS[0])
    assert t["report_id"] == "PCB_5M1E_20251216_0119"
    assert [event["field"] for event in t["events"]] == [
        "Release_Date",
        "Meeting_5m1e",
        "Date_Send",
        "Date_Approve",
        "Date_Removal",
        "Release_Status",
    ]
    assert t["events"][0]["value"] == "2026-01-06T08:29"
    assert t["events"][2]["value"] is None
    assert "không có thời điểm từng bước" in t["note"]


def test_filter_reports_by_step_waiting():
    assert ids(reports.filter_reports_by_step(REPORTS, 16, "1")) == [
        "PCB_5M1E_20251216_0119",
    ]


def test_filter_reports_by_step_skipped():
    assert ids(reports.filter_reports_by_step(REPORTS, "11", "3")) == [
        "PCB_5M1E_20260106_0200",
    ]


def test_filter_reports_by_step_done_and_not_reached():
    done = reports.filter_reports_by_step(REPORTS, 5, 2)
    assert len(done) == 4
    not_reached = ids(reports.filter_reports_by_step(REPORTS, 17, "0"))
    assert not_reached == [
        "PCB_5M1E_20260106_0200",
        "PCB_5M1E_20251216_0119",
    ]


def test_filter_reports_by_step_accepts_status_alias():
    rows = reports.filter_reports_by_step(REPORTS, "16", "đang chờ")
    assert ids(rows) == ["PCB_5M1E_20251216_0119"]


def test_filter_reports_by_step_rejects_invalid_step():
    try:
        reports.filter_reports_by_step(REPORTS, 31, "1")
    except ValueError as exc:
        assert "step" in str(exc).lower()
    else:
        raise AssertionError("step ngoài 1-30 phải raise ValueError")


def test_similar_reports_ranks_shared_change_text():
    from fivem1e_fakes import make_report

    extra = make_report(
        "PCB_5M1E_20260108_0500",
        "HB-C04-2601-05",
        "Đánh giá khởi động máy Hot press lần hai",
        waiting="05",
        description="Máy mới cho nhà máy mới",
        reason="Máy mới",
    )
    rows = REPORTS + [extra]

    source, matches = reports.similar_reports(
        rows, "PCB_5M1E_20251216_0119", limit=2
    )

    assert source["Report_Id"] == "PCB_5M1E_20251216_0119"
    assert matches[0]["report_id"] == "PCB_5M1E_20260108_0500"
    assert matches[0]["matched_terms"]
    assert matches[0]["score"] > 0


def test_similar_reports_ignores_weak_overlap():
    source, matches = reports.similar_reports(REPORTS, "PCB_5M1E_20251216_0119")
    assert source["Report_Id"] == "PCB_5M1E_20251216_0119"
    assert matches == []


def test_similar_reports_source_not_found():
    source, matches = reports.similar_reports(REPORTS, "KHONG_TON_TAI")
    assert source is None
    assert matches == []
