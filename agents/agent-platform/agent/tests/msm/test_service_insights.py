"""Service insights (I1 PIC load, I2 stuck) — fake client, no network."""
import datetime as dt
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # agent/
sys.path.insert(0, str(Path(__file__).resolve().parent))       # tests/msm → fakes

from fakes import FakeServiceClient  # noqa: E402
from domain.msm import rules as domain  # noqa: E402
from domain.msm.client import MsmApiError, MsmAuthError  # noqa: E402
from domain.msm.insight.service_insights import (  # noqa: E402
    InsightAuthError, baseline_check, run_pic_load, run_stuck, status_rows)

TODAY = dt.date(2026, 11, 4)
NOW = dt.datetime(2026, 11, 4, 9, 0, tzinfo=domain.TZ)
D = domain.parse_date


def _m(mid, status="In progress", due="2026-12-30", **kw):
    return {"machineId": mid, "machineName": f"Máy {mid}", "status": "Active",
            "calibrationStatus": status, "nextCalibration": D(due) if due else None,
            "pic": "u1", **kw}


def _stuck_tables():
    return {
        "MSM_MACHINE_GET_001": [
            _m("A", due="2026-10-20"),
            _m("B", due="2026-10-30"),
            _m("C"),
            _m("E", status="Not due yet", due="2027-06-01"),
            _m("F"),
        ],
        "MSM_MACHINE_CALIB_JUDGE_GET_001": [
            {"machineId": "A", "calibrationUnit": ""},
            {"machineId": "B", "calibrationUnit": ""},
            {"machineId": "F", "calibrationUnit": "VMI", "calibrationDate": D("2026-11-01")},
        ],
        "MSM_MACHINE_CALIB_JUDGE_GET_002": [
            {"machineId": "B", "calibrationDate": D("2026-09-01"), "effective": "Y"},
            {"machineId": "B", "calibrationDate": D("2026-10-01"), "effective": "N"},
        ],
        "MSA_JUDGE_GET_001": [
            {"machineId": "D", "machineName": "Máy D", "year": 2026,
             "planDateUnix": f"1:{D('2026-10-01')},2:{D('2027-04-01')}", "resultDateUnix": ""},
        ],
        "SLM_USER_GET_001": [{"userName": "u1", "fullName": "Nguyễn Văn A"}],
    }


def test_fake_service_client_pagination_defaults_to_row_count():
    assert FakeServiceClient({"X": [{"a": 1}]}).get("X")["pagination"] == {"totalRecords": 1}


# ---------------- I2 stuck

def test_matches_stuck_items_rules():
    out = run_stuck(FakeServiceClient(_stuck_tables()), now=NOW)
    assert [(c["entities"]["machine_id"], c["id"].split(":")[2]) for c in out["cards"]] == [
        ("D", "R4"), ("A", "R1"), ("B", "R2"), ("C", "R3")]
    a = next(c for c in out["cards"] if c["entities"]["machine_id"] == "A")
    assert a["id"] == "stuck:A:R1"
    assert a["title"] == "Máy A kẹt: Đang hiệu chuẩn nhưng đã quá hạn 15 ngày"
    assert a["detail"] == ("Trễ 15 ngày. PIC: u1 (Nguyễn Văn A). "
                           "Bước tiếp theo: Nhập kết quả hiệu chuẩn ngay")
    assert a["entities"] == {"machine_id": "A", "pic": "u1"}
    assert a["ask"] == "Vì sao máy A bị kẹt và ai cần xử lý?"
    r3 = next(c for c in out["cards"] if c["entities"]["machine_id"] == "C")
    assert r3["detail"].startswith("Trễ 0 ngày.")
    r4 = out["cards"][0]
    assert r4["id"] == "stuck:D:R4:Nhập kết quả MSA kỳ 1"
    assert out["metrics"]["stuck"] == 4
    assert out["insight"] == "stuck" and out["scope"] == "all" and out["stale"] is False


def test_auth_error_fails_whole_insight_not_swallowed():
    client = FakeServiceClient(_stuck_tables(),
                               fail={"MSM_MACHINE_CALIB_JUDGE_GET_001|A": MsmAuthError("x")})
    with pytest.raises(InsightAuthError):
        run_stuck(client, now=NOW)


def test_failed_signin_text_is_auth_error():
    client = FakeServiceClient(_stuck_tables(),
                               fail={"MSM_MACHINE_GET_001": MsmApiError("signin 401: bad")})
    with pytest.raises(InsightAuthError):
        run_stuck(client, now=NOW)


def test_http_401_text_is_auth_error():
    client = FakeServiceClient(
        _stuck_tables(),
        fail={"MSM_MACHINE_CALIB_JUDGE_GET_001|A":
              MsmApiError("MSM_MACHINE_CALIB_JUDGE_GET_001 HTTP 401: no")})
    with pytest.raises(InsightAuthError):
        run_stuck(client, now=NOW)


def test_signin_cap_error_is_auth_error():
    client = FakeServiceClient(_stuck_tables(),
                               fail={"MSM_MACHINE_CALIB_JUDGE_GET_001|A":
                                     MsmAuthError("sign-in cap reached")})
    with pytest.raises(InsightAuthError):
        run_stuck(client, now=NOW)


def test_non_auth_exception_counted_partial():
    client = FakeServiceClient(_stuck_tables(),
                               fail={"MSM_MACHINE_CALIB_JUDGE_GET_001|A": RuntimeError("boom")})
    out = run_stuck(client, now=NOW)
    assert out["coverage"]["per_machine_errors"] == 1
    assert out["partial"] is True
    ids = {c["entities"]["machine_id"] for c in out["cards"]}
    assert {"B", "C", "D"} <= ids


def test_user_lookup_failure_counted_partial():
    client = FakeServiceClient(_stuck_tables(), fail={"SLM_USER_GET_001": RuntimeError("boom")})
    out = run_stuck(client, now=NOW)
    assert out["coverage"]["per_machine_errors"] >= 1
    assert out["partial"] is True


def test_machine_list_failure_fails_call():
    client = FakeServiceClient(_stuck_tables(), fail={"MSM_MACHINE_GET_001": RuntimeError("boom")})
    with pytest.raises(MsmApiError):
        run_stuck(client, now=NOW)


def _idle_fleet(n):
    return [_m(f"M{i}", status="Not due yet", due="2027-06-01", pic="")
            for i in range(n)]


def test_fleet_999_rows_is_partial():
    out = run_stuck(FakeServiceClient({"MSM_MACHINE_GET_001": _idle_fleet(999)}), now=NOW)
    assert out["partial"] is True
    assert out["coverage"]["machines_seen"] == 999


def test_fleet_1000_plus_is_partial():
    tables = {"MSM_MACHINE_GET_001": _idle_fleet(1001)}
    out = run_stuck(FakeServiceClient(tables, totals={"MSM_MACHINE_GET_001": 1001}), now=NOW)
    assert out["partial"] is True


def test_pagination_total_mismatch_is_partial():
    tables = {"MSM_MACHINE_GET_001": _idle_fleet(40)}
    out = run_stuck(FakeServiceClient(tables, totals={"MSM_MACHINE_GET_001": 55}), now=NOW)
    assert out["partial"] is True
    assert out["coverage"]["pagination_total"] == 55


def test_missing_pagination_is_partial():
    tables = {"MSM_MACHINE_GET_001": _idle_fleet(5)}
    out = run_stuck(FakeServiceClient(tables, no_pagination=True), now=NOW)
    assert out["partial"] is True
    assert out["coverage"]["pagination_total"] is None


def test_computed_at_present_and_iso():
    out = run_stuck(FakeServiceClient(_stuck_tables()), now=NOW)
    assert out["computed_at"] == NOW.isoformat()
    parsed = dt.datetime.fromisoformat(out["computed_at"])
    assert parsed.tzinfo is not None


def test_same_data_same_card_ids():
    first = run_stuck(FakeServiceClient(_stuck_tables()), now=NOW)
    second = run_stuck(FakeServiceClient(_stuck_tables()), now=NOW)
    assert [c["id"] for c in first["cards"]] == [c["id"] for c in second["cards"]]


def test_card_fields_non_empty_and_entities_not_empty():
    out = run_stuck(FakeServiceClient(_stuck_tables()), now=NOW)
    for card in out["cards"]:
        assert card["id"] and card["kind"] and card["title"] and card["detail"]
        assert card["severity"] in ("warn", "info")
        assert card["ask"]
        assert card["entities"]


def test_r4_ids_unique_per_period():
    tables = {
        "MSM_MACHINE_GET_001": [_m("D", status="Not due yet", due="2027-06-01", pic="")],
        "MSA_JUDGE_GET_001": [
            {"machineId": "D", "machineName": "Máy D", "year": 2026,
             "planDateUnix": f"1:{D('2026-10-01')},2:{D('2026-10-02')}", "resultDateUnix": ""},
        ],
    }
    out = run_stuck(FakeServiceClient(tables), now=NOW)
    ids = [c["id"] for c in out["cards"]]
    assert ids == ["stuck:D:R4:Nhập kết quả MSA kỳ 1", "stuck:D:R4:Nhập kết quả MSA kỳ 2"]


def test_counters_thread_safe():
    machines = [_m(f"M{i:02d}", due="2027-06-01", pic="u1") for i in range(20)]
    tables = {
        "MSM_MACHINE_GET_001": machines,
        "MSM_MACHINE_CALIB_JUDGE_GET_001": [
            {"machineId": m["machineId"], "calibrationUnit": "VMI"} for m in machines],
        "SLM_USER_GET_001": [{"userName": "u1", "fullName": "Nguyễn Văn A"}],
    }
    client = FakeServiceClient(tables)
    out = run_stuck(client, now=NOW)
    assert out["source_calls"] == client.calls


def test_scope_other_than_all_raises():
    with pytest.raises(ValueError):
        run_stuck(FakeServiceClient(_stuck_tables()), now=NOW, scope="pic")


# ---------------- I1 PIC load

def _days(offset):
    return D((TODAY + dt.timedelta(days=offset)).isoformat())


def _machines():
    return {
        "MSM_MACHINE_GET_001": [
            _m("M1", status="Not due yet", due=None, pic="u1"),
            _m("M2", status="Not due yet", due=None, pic="u1"),
            _m("M3", status="Not due yet", due=None, pic="u2"),
            _m("M4", status="Overdue", due=None, pic="u2"),
            {"machineId": "M5", "machineName": "Máy M5", "status": "Active",
             "calibrationStatus": "Not due yet", "nextCalibration": None, "pic": ""},
            _m("M6", status="Not due yet", due=None, pic="u1, u2"),
        ],
        "SLM_USER_GET_001": [
            {"userName": "u1", "fullName": "Nguyễn Văn A"},
            {"userName": "u2", "fullName": "Trần Văn B"},
        ],
    }


def _pic_machines():
    tables = _machines()
    rows = tables["MSM_MACHINE_GET_001"]
    offsets = {"M1": 0, "M2": 7, "M3": 8, "M4": -1, "M6": 3}
    for row in rows:
        if row["machineId"] in offsets:
            row["nextCalibration"] = _days(offsets[row["machineId"]])
    return tables


def _cards_by_pic(out):
    return {c["entities"].get("pic"): c for c in out["cards"] if c["entities"].get("pic")}


def test_pic_load_window_edges():
    out = run_pic_load(FakeServiceClient(_pic_machines()), now=NOW)
    assert out["metrics"] == {"machines_due": 3, "machines_overdue": 2, "pics": 2,
                              "machines_without_pic": 1, "no_due_date": 1}
    cards = _cards_by_pic(out)
    assert set(cards) == {"u1", "u2"}
    assert cards["u1"]["title"] == "u1 (Nguyễn Văn A) có 3 máy đến hạn trong 7 ngày"
    assert cards["u2"]["title"] == "u2 (Trần Văn B) có 1 máy đến hạn trong 7 ngày"


def test_pic_load_title_when_only_overdue():
    tables = {
        "MSM_MACHINE_GET_001": [
            _m("M7", status="Not due yet", due=None, pic="u1",
               nextCalibration=_days(5)),
            _m("M8", status="Overdue", due=None, pic="u2",
               nextCalibration=_days(-1)),
        ],
        "SLM_USER_GET_001": [
            {"userName": "u1", "fullName": "Nguyễn Văn A"},
            {"userName": "u2", "fullName": "Trần Văn B"},
        ],
    }
    out = run_pic_load(FakeServiceClient(tables), now=NOW)
    cards = _cards_by_pic(out)
    assert cards["u1"]["title"] == "u1 (Nguyễn Văn A) có 1 máy đến hạn trong 7 ngày"
    assert cards["u2"]["title"] == "u2 (Trần Văn B) có 1 máy quá hạn hiệu chuẩn"


def test_service_user_not_named_admin_gets_all_pics():
    first = run_pic_load(FakeServiceClient(_pic_machines(), username="svc-reader"), now=NOW)
    second = run_pic_load(FakeServiceClient(_pic_machines(), username="admin"), now=NOW)
    assert set(_cards_by_pic(first)) == {"u1", "u2"}
    assert first == second


def test_multi_pic_machine_counts_for_each():
    out = run_pic_load(FakeServiceClient(_pic_machines()), now=NOW)
    cards = _cards_by_pic(out)
    assert "3 máy" in cards["u1"]["title"]
    assert cards["u2"]["detail"].startswith("Đã quá hạn: 1 máy.")


def test_no_pic_card_entities_not_empty():
    out = run_pic_load(FakeServiceClient(_pic_machines()), now=NOW)
    card = out["cards"][-1]
    assert card["entities"] == {"no_pic": True}
    assert card["id"] == f"pic_load:none:{TODAY.isoformat()}"
    assert card["title"] == "1 máy quá hạn hiệu chuẩn chưa có người phụ trách"


def test_pic_load_partial_on_999_and_missing_pagination():
    fleet = [_m(f"M{i}", status="Not due yet", due="2027-06-01", pic="") for i in range(999)]
    first = run_pic_load(FakeServiceClient({"MSM_MACHINE_GET_001": fleet}), now=NOW)
    assert first["partial"] is True
    second = run_pic_load(
        FakeServiceClient({"MSM_MACHINE_GET_001": fleet[:5]}, no_pagination=True), now=NOW)
    assert second["partial"] is True
    assert second["coverage"]["pagination_total"] is None


def test_pic_load_card_ids_stable_and_fields_non_empty():
    first = run_pic_load(FakeServiceClient(_pic_machines()), now=NOW)
    second = run_pic_load(FakeServiceClient(_pic_machines()), now=NOW)
    assert [c["id"] for c in first["cards"]] == [c["id"] for c in second["cards"]]
    for card in first["cards"]:
        assert card["kind"] == "pic_load"
        assert card["id"] and card["title"] and card["detail"] and card["ask"]
        assert card["severity"] in ("warn", "info")
        assert card["entities"]


def test_pic_load_auth_error_fails_call():
    client = FakeServiceClient(_pic_machines(),
                               fail={"MSM_MACHINE_GET_001": MsmApiError("signin 401: x")})
    with pytest.raises(InsightAuthError):
        run_pic_load(client, now=NOW)


def test_card_order_deterministic():
    first = run_pic_load(FakeServiceClient(_pic_machines()), now=NOW)
    second = run_pic_load(FakeServiceClient(_pic_machines()), now=NOW)
    order = [c["id"] for c in first["cards"]]
    assert order == [c["id"] for c in second["cards"]]
    assert order == [f"pic_load:u2:{TODAY.isoformat()}",
                     f"pic_load:u1:{TODAY.isoformat()}",
                     f"pic_load:none:{TODAY.isoformat()}"]


# ---------------- baseline and status rows

def _status_tables():
    return {
        "MSM_MACHINE_GET_001": [
            _m("S1", status="Not due yet", due=None, pic="",
               nextCalibration=_days(-3)),
            _m("S2", status="Not due yet", due=None, pic="",
               nextCalibration=_days(10)),
            _m("S3", status="Overdue", due=None, pic="",
               nextCalibration=_days(-10)),
            {"machineId": "S4", "machineName": "Máy S4", "status": "Scrap",
             "calibrationStatus": "Not due yet", "nextCalibration": None, "pic": ""},
            {"machineId": "S5", "machineName": "Máy S5", "status": "Unused",
             "calibrationStatus": "Not due yet", "nextCalibration": None, "pic": ""},
        ],
    }


def _rows_by_id(out):
    return {r["id"]: r for r in out["rows"]}


def test_status_rows_totals_match_fixture():
    out = status_rows(FakeServiceClient(_status_tables()), now=NOW)
    rows = _rows_by_id(out)
    assert rows["overview:total"]["value"] == 5
    assert rows["overview:status:overdue"]["value"] == 2
    assert rows["overview:status:expiring-soon"]["value"] == 1
    assert rows["overview:total"]["label"] == "Tổng số thiết bị"
    assert rows["overview:status:overdue"]["label"] == "Đang hoạt động: Overdue"


def test_status_rows_envelope_has_computed_at_scope_partial_coverage():
    out = status_rows(FakeServiceClient(_status_tables()), now=NOW)
    assert out["computed_at"] == NOW.isoformat()
    assert out["scope"] == "all"
    assert out["partial"] is False
    assert out["coverage"] == {"machines_seen": 5, "pagination_total": 5,
                               "per_machine_errors": 0}
    assert out["source_calls"] == 1
    assert all(r["computed_at"] == NOW.isoformat() and r["scope"] == "all"
               for r in out["rows"])


def test_overdue_matches_status_rows_rule():
    pic = run_pic_load(FakeServiceClient(_pic_machines()), now=NOW)
    rows = _rows_by_id(status_rows(FakeServiceClient(_pic_machines()), now=NOW))
    assert pic["metrics"]["machines_overdue"] == rows["overview:status:overdue"]["value"]


def test_baseline_below_minimum():
    assert baseline_check(5, 40, minimum=10, max_drop=0.2) == {
        "ok": False, "machines": 5, "previous": 40, "reason": "below_minimum"}


def test_baseline_drop_over_20_percent():
    assert baseline_check(31, 40, minimum=10, max_drop=0.2) == {
        "ok": False, "machines": 31, "previous": 40, "reason": "drop"}


def test_baseline_exactly_20_percent_is_ok():
    assert baseline_check(32, 40, minimum=10, max_drop=0.2)["ok"] is True


def test_baseline_ok():
    assert baseline_check(40, 40, minimum=10, max_drop=0.2) == {
        "ok": True, "machines": 40, "previous": 40, "reason": None}


def test_baseline_no_previous_only_minimum_applies():
    assert baseline_check(12, None, minimum=10, max_drop=0.2)["ok"] is True
    assert baseline_check(5, None, minimum=10, max_drop=0.2)["reason"] == "below_minimum"
