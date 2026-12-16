"""Test tools/lookup.py (002 luồng A): danh mục bộ phận/người, khớp mờ, tool list_departments;
và khớp mếu department/pic trong search_machines (A5)."""
import datetime as dt

import pytest

from domain.msm import config, rules as domain
from domain.msm.tools import lookup


DEPTS = ["LASER DRILLING", "LASER HOLE INSPECTION", "PLATING", "LASER DRILLING,PLATING"]
USERS = [{"userName": "hainv", "fullName": "Nguyễn Văn Hải", "email": "h1@x.vn", "divisionName": "PD"},
         {"userName": "haitt", "fullName": "Trần Thị Hải", "email": "h2@x.vn", "divisionName": "QA"}]


def _machine(mid, dept, pic="hainv"):
    return {"machineId": mid, "machineName": f"Máy {mid}", "status": "Active",
            "calibrationStatus": "Start calibration",
            "nextCalibration": domain.parse_date("2027-06-01"),
            "departmentId": dept, "pic": pic}


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)


@pytest.fixture
def dept_tb(client, clock):
    client.tables["MSM_MACHINE_GET_001"] = [
        _machine("M1", "LASER DRILLING"), _machine("M2", "LASER HOLE INSPECTION", pic="haitt"),
        _machine("M3", "PLATING"), _machine("M4", "LASER DRILLING,PLATING")]
    client.tables["SLM_USER_GET_001"] = USERS
    client.tables["MSM_PROCESS_PHYSICAL_GET"] = []
    client.tables["MSM_MACHINE_DEPARTMENT_GET"] = []
    return client


@pytest.fixture
def tb(dept_tb):
    from domain.msm.tools import Toolbox
    return Toolbox(dept_tb, kb=object())


# ---------------- A4: departments + cache 10 phút

def test_departments_distinct_split_comma(tb):
    assert lookup.departments(tb) == ["LASER DRILLING", "LASER HOLE INSPECTION", "PLATING"]


def test_departments_cached_10_minutes(tb, clock):
    calls = []
    orig = tb.c.rows

    def counting(api, params=None):
        calls.append(api)
        return orig(api, params)

    tb.c.rows = counting
    d1 = lookup.departments(tb)
    initial_calls = len(calls)
    assert initial_calls > 0
    assert lookup.departments(tb) == d1
    assert len(calls) == initial_calls              # còn hạn cache → không gọi API
    assert tb._depts[0] == id(tb.c)                 # shape (id(tb.c), ts, list)
    clock(minutes=11)
    lookup.departments(tb)
    assert len(calls) == initial_calls * 2          # quá 10 phút → hỏi lại API


def test_departments_fallback_reads_machine_list(tb):
    """Khi master rỗng, fallback đọc MSM_MACHINE_GET_001."""
    calls = []
    orig = tb.c.rows

    def counting(api, params=None):
        calls.append(api)
        return orig(api, params)

    tb.c.rows = counting
    lookup.departments(tb)
    assert "MSM_MACHINE_GET_001" in calls


def test_list_departments_tool(tb):
    out = tb.call("list_departments", {})
    assert out["count"] == 3
    assert "LASER DRILLING" in out["departments"]


# ---------------- A4: match_department / match_person

def test_match_department_contains_both_ways():
    names = ["LASER DRILLING", "LASER HOLE INSPECTION", "PLATING"]
    assert set(lookup.match_department("laser", names)) == {"LASER DRILLING", "LASER HOLE INSPECTION"}
    assert lookup.match_department("PLATING", names) == ["PLATING"]
    # chứa-ngược: q chứa tên đầy đủ (kèm số/phụ)
    assert "PLATING" in lookup.match_department("xưởng PLATING 2", names)


def test_match_department_fuzzy_typo():
    names = ["LASER DRILLING", "LASER HOLE INSPECTION", "PLATING"]
    assert lookup.match_department("laser drillng", names) == ["LASER DRILLING"]


def test_match_department_no_match_empty():
    assert lookup.match_department("PD", ["LASER DRILLING", "PLATING"]) == []


def test_match_person_accent_insensitive():
    assert len(lookup.match_person("Hải", USERS)) == 2
    assert lookup.match_person("haitt", USERS) == [USERS[1]]
    assert lookup.match_person("không có ai", USERS) == []


def test_match_person_preserves_real_name_with_filler_homophone():
    users = [{"userName": "099999", "fullName": "Nguyễn Văn Thôi"}]
    # Tên thật giữ nguyên, không bị cắt "Thôi" thành "Nguyễn Văn".
    assert len(lookup.match_person("Nguyễn Văn Thôi", users)) == 1
    users2 = [{"userName": "004970", "fullName": "Nguyễn Thị Thanh"}]
    assert len(lookup.match_person("nguyễn thị thanh thôi", users2)) == 1
    assert len(lookup.match_person("chỉ nguyễn thị thanh thôi nhé", users2)) == 1


def test_match_person_retries_after_stripping_multiple_fillers():
    users = [{"userName": "004970", "fullName": "Nguyễn Thị Thanh"}]
    assert len(lookup.match_person("chỉ nguyễn thị thanh thôi nhé nha đi ạ", users)) == 1


# ---------------- A5: khớp mờ department/pic trong search_machines

def test_search_department_no_match_suggests(tb):
    out = tb.call("search_machines", {"department": "PD"})
    assert out["count"] == 0
    assert 0 < len(out["suggestions"]) <= 3           # ≤3 tên bộ phận gần nhất
    assert any("PLATING" in s or "LASER" in s for s in out["suggestions"])


def test_search_department_multiple_matches(tb):
    out = tb.call("search_machines", {"department": "laser"})
    assert out["matched_departments"] == ["LASER DRILLING", "LASER HOLE INSPECTION"]
    assert out["count"] == 3                          # M1, M2 và máy nhiều bộ phận M4
    assert out["note"].startswith("Khớp 2 bộ phận:")
    assert "hỏi người dùng nếu cần thu hẹp" in out["note"]


def test_search_department_single_match_includes_multi_dept_machine(tb):
    out = tb.call("search_machines", {"department": "plating"})
    assert out["count"] == 2                          # M3 + M4 (LASER DRILLING,PLATING)
    ids = {m["machineId"] for m in out["machines"]}
    assert ids == {"M3", "M4"}
    assert "matched_departments" not in out           # 1 khớp → không có note
    assert "_view" in out and "_llm" in out


def test_search_pic_fuzzy_by_name(tb):
    out = tb.call("search_machines", {"pic": "Hải"})
    assert out["count"] == 4                          # cả 2 người khớp → lọc theo tất cả
    out = tb.call("search_machines", {"pic": "haitt"})
    assert out["count"] == 1                          # mã chính xác → chỉ máy của haitt


def test_search_pic_no_match_suggests(tb):
    out = tb.call("search_machines", {"pic": "ngô quang"})
    assert out["count"] == 0
    assert 0 < len(out["suggestions"]) <= 3


def test_exact_department_name_does_not_pull_similar():
    from domain.msm.tools.lookup import match_department
    names = ["LASER DRILLING", "XRAY DRILLING", "LASER HOLE INSPECTION"]
    assert match_department("LASER DRILLING", names) == ["LASER DRILLING"]
    assert match_department("laser drilling", names) == ["LASER DRILLING"]
    assert set(match_department("drilling", names)) == {"LASER DRILLING", "XRAY DRILLING"}
