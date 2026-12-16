import datetime as dt

import pytest

from fakes import FakeClient
from domain.msm import rules as domain
from domain.msm.insight.stuck import stuck_items
from domain.msm.insight.compare import compare_groups
from domain.msm.tools import Toolbox

TODAY = dt.date(2026, 11, 4)


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    from domain.msm import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)


D = domain.parse_date


def _m(mid, status="In progress", due="2026-12-30", **kw):
    return {"machineId": mid, "machineName": f"Máy {mid}", "status": "Active",
            "calibrationStatus": status, "nextCalibration": D(due), "pic": "u1", **kw}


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


@pytest.fixture
def stuck_tb(clock):
    return Toolbox(FakeClient(_stuck_tables()), kb=object())


def test_stuck_rules_and_order(stuck_tb):
    items = stuck_items(stuck_tb, TODAY)
    assert [(i["machineId"], i["rule"], i["days_late"]) for i in items] == [
        ("D", "R4", 34), ("A", "R1", 15), ("B", "R2", 5), ("C", "R3", 0)]
    a = items[1]
    assert a["next_step"] == "Nhập kết quả hiệu chuẩn ngay"
    assert a["reason"] == "Đang hiệu chuẩn nhưng đã quá hạn 15 ngày"
    assert a["pic"] == "u1 (Nguyễn Văn A)"
    assert items[2]["next_step"] == "Hiệu chuẩn lại"
    assert items[0]["next_step"] == "Nhập kết quả MSA kỳ 1"


def test_r2_not_duplicated_in_r1(stuck_tb):
    rules = [i["rule"] for i in stuck_items(stuck_tb, TODAY) if i["machineId"] == "B"]
    assert rules == ["R2"]

def test_r2_mixed_timestamp_types(stuck_tb):
    stuck_tb.c.tables["MSM_MACHINE_CALIB_JUDGE_GET_002"] = [
        {"machineId": "A", "calibrationDate": "1759276800", "effective": "Y"},
        {"machineId": "A", "calibrationDate": 1761955200, "effective": "N"},
    ]
    items = stuck_items(stuck_tb, TODAY)
    assert next(i for i in items if i["machineId"] == "A")["rule"] == "R2"

def test_r1_reuses_open_cycle_row(stuck_tb, monkeypatch):
    calls = []
    orig = stuck_tb.c.rows
    def spy(api, params=None):
        if api == "MSM_MACHINE_CALIB_JUDGE_GET_001":
            calls.append((params or {}).get("machineId"))
        return orig(api, params)
    monkeypatch.setattr(stuck_tb.c, "rows", spy)
    a = next(i for i in stuck_items(stuck_tb, TODAY) if i["machineId"] == "A")
    assert calls.count("A") == 1
    assert a["next_step"] == "Nhập kết quả hiệu chuẩn ngay"


def test_only_in_progress_machines_get_per_machine_calls(stuck_tb, monkeypatch):
    seen = []
    orig = stuck_tb.c.rows

    def spy(api, params=None):
        if api.startswith("MSM_MACHINE_CALIB_JUDGE_GET_00"):
            seen.append((params or {}).get("machineId"))
        return orig(api, params)

    monkeypatch.setattr(stuck_tb.c, "rows", spy)
    stuck_items(stuck_tb, TODAY)
    assert "E" not in seen and None not in seen


def _cmp_rows():
    return [
        {"machineId": "a", "status": "Active", "calibrationStatus": "Not due yet",
         "nextCalibration": D("2026-10-01"), "departmentId": "LASER DRILLING", "pic": "u1"},
        {"machineId": "b", "status": "Active", "calibrationStatus": "Not due yet",
         "nextCalibration": D("2026-11-20"), "departmentId": "LASER DRILLING,PLATING", "pic": "u1,u2"},
        {"machineId": "c", "status": "Active", "calibrationStatus": "In progress",
         "nextCalibration": D("2026-12-20"), "departmentId": "PLATING", "pic": "u2"},
        {"machineId": "d", "status": "Broken", "calibrationStatus": "Not due yet",
         "nextCalibration": None, "departmentId": "PLATING", "pic": "u2"},
        {"machineId": "e", "status": "Active", "calibrationStatus": "Not due yet",
         "nextCalibration": D("2027-06-01"), "departmentId": "", "pic": ""},
    ]


def test_compare_by_department():
    out = compare_groups(_cmp_rows(), "department", today=TODAY)
    assert [(g["group"], g["total"], g["overdue"], g["expiringSoon"], g["inProgress"], g["overduePct"])
            for g in out] == [
        ("LASER DRILLING", 2, 1, 1, 0, 50.0),
        ("PLATING", 2, 0, 1, 1, 0.0),
        ("(không có)", 1, 0, 0, 0, 0.0)]


def test_compare_by_pic_uses_name_of():
    out = compare_groups(_cmp_rows(), "pic", name_of=lambda c: c.upper(), today=TODAY)
    assert [(g["group"], g["total"], g["overdue"]) for g in out][:2] == [("U1", 2, 1), ("U2", 2, 0)]


def test_compare_rejects_unknown_by():
    with pytest.raises(ValueError):
        compare_groups([], "model")


def test_get_stuck_items_tool(stuck_tb):
    out = stuck_tb.call("get_stuck_items", {})
    assert out["count"] == 4
    assert out["_view"]["kind"] == "table" and out["_view"]["columns"][2] == "Quy tắc"
    assert out["_llm"]["total"] == 4


def test_compare_groups_tool(clock):
    tb = Toolbox(FakeClient({"MSM_MACHINE_GET_001": _cmp_rows()}), kb=object())
    out = tb.call("compare_groups", {"by": "department"})
    assert out["by"] == "department" and out["count"] == 3
    assert out["groups"][0]["group"] == "LASER DRILLING"
    assert out["_view"]["title"] == "So sánh theo bộ phận"


def test_new_tools_are_read_only():
    from domain.msm.tools import WRITE_TOOLS
    assert {"get_stuck_items", "compare_groups"}.isdisjoint(WRITE_TOOLS)
