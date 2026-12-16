"""Test tools/views.py (002 luồng A): table_view + llm_digest + tool_message + extract_view,
và phần `_view`/`_llm` gắn vào tool đọc (luồng A2), normalize_month (A6), _cert_for (A8)."""
import csv
import json

import pytest

from domain.msm import config, rules as domain
from domain.msm.insight import export
from domain.msm.tools import views


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)


def _machine_row(i):
    return {"machineId": f"M{i}", "machineName": f"Máy {i}", "displayStatus": "Overdue",
            "currentDueDate": "2026-10-01", "daysLeft": -4, "pic": "hainv",
            "departmentId": "LASER DRILLING"}


# ---------------- A1: table_view

def test_table_view_caps_15_rows():
    rows = [_machine_row(i) for i in range(40)]
    v = views.table_view("machines", rows, 40, "Máy quá hạn")
    assert v["kind"] == "table"
    assert v["title"] == "Máy quá hạn"
    assert len(v["rows"]) == 15
    assert v["total"] == 40
    assert v["export_id"]                              # luôn có khi ≥ 1 dòng
    p = export.path_for(v["export_id"])
    with p.open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.reader(f))
    assert len(data) == 41                             # header + đủ 40 dòng
    assert data[1][0] == "M0" and data[40][0] == "M39"


def test_table_view_columns_per_kind():
    cols = {
        "machines": ["Mã máy", "Tên", "Trạng thái", "Hạn hiện tại", "Còn/trễ (ngày)", "PIC", "Bộ phận"],
        "plan": ["Mã máy", "Tên", "Bộ phận", "PIC", "Hạn"],
        "msa": ["Mã máy", "Đối tượng", "Năm", "Kỳ kế tiếp", "Kế hoạch", "Kết quả"],
        "people": ["Mã NV", "Họ tên", "Email", "Bộ phận"],
        "stuck": ["Mã máy", "Tên", "Quy tắc", "Lý do", "Trễ (ngày)", "PIC", "Bước tiếp"],
        "compare": ["Nhóm", "Tổng", "Quá hạn", "Sắp hạn", "Đang làm", "% quá hạn"],
    }
    for kind, want in cols.items():
        v = views.table_view(kind, [], 0, "t")
        assert v["columns"] == want, kind
        assert v["rows"] == []
        assert v["export_id"] is None                  # 0 dòng → không xuất file


def test_table_view_3_rows_still_exports():
    v = views.table_view("people", [{"userName": "hainv", "fullName": "Nguyễn Văn Hải",
                                     "email": "h@x.vn", "divisionName": "PD"}], 1, "Nhân viên")
    assert v["rows"] == [["hainv", "Nguyễn Văn Hải", "h@x.vn", "PD"]]
    assert v["total"] == 1 and v["export_id"]


def test_table_view_cells_from_row_keys():
    """Mỗi kind đọc đúng khoá của dòng (hợp đồng với các tool trả rows)."""
    v = views.table_view("plan", [{"machineId": "M1", "machineName": "Máy 1",
                                   "departmentName": "PD", "pic": "hainv", "due": "2026-11-15"}], 1, "p")
    assert v["rows"] == [["M1", "Máy 1", "PD", "hainv", "2026-11-15"]]
    v = views.table_view("msa", [{"machineId": "M1", "object": "dim", "year": 2026,
                                  "nextEditablePeriod": "kỳ 2",
                                  "plan": {"kỳ 1": "2026-01-15"},
                                  "result": {"kỳ 1": "2026-02-15"}}], 1, "m")
    assert v["rows"] == [["M1", "dim", 2026, "kỳ 2", "kỳ 1: 2026-01-15", "kỳ 1: 2026-02-15"]]
    v = views.table_view("stuck", [{"machineId": "M1", "machineName": "Máy 1", "rule": "R1",
                                    "reason": "đang hiệu chuẩn quá hạn", "days_late": 3,
                                    "pic": "hainv", "next_step": "Nhập/hoàn tất phán định"}], 1, "s")
    assert v["rows"] == [["M1", "Máy 1", "R1", "đang hiệu chuẩn quá hạn", 3, "hainv",
                          "Nhập/hoàn tất phán định"]]
    v = views.table_view("compare", [{"group": "LASER DRILLING", "total": 3, "overdue": 1,
                                      "expiringSoon": 1, "inProgress": 1, "overduePct": "33%"}], 1, "c")
    assert v["rows"] == [["LASER DRILLING", 3, 1, 1, 1, "33%"]]


# ---------------- A1: llm_digest

def test_llm_digest_counts_by_status():
    rows = [
        _machine_row(0), _machine_row(1),
        {**_machine_row(2), "displayStatus": "In progress"},
        {**_machine_row(3), "displayStatus": "Expiring soon", "departmentId": "PLATING"},
    ]
    d = views.llm_digest("machines", rows, 4)
    assert d["total"] == 4
    assert d["by_status"] == {"Overdue": 2, "In progress": 1, "Expiring soon": 1}
    assert d["by_department"] == {"LASER DRILLING": 3, "PLATING": 1}
    assert d["truncated"] is False
    assert len(d["rows"]) == 4
    assert d["rows"][0] == {"Mã máy": "M0", "Tên": "Máy 0", "Trạng thái": "Overdue",
                            "Hạn hiện tại": "2026-10-01", "Còn/trễ (ngày)": -4,
                            "PIC": "hainv", "Bộ phận": "LASER DRILLING"}


def test_llm_digest_caps_15_rows_and_truncated():
    rows = [_machine_row(i) for i in range(40)]
    d = views.llm_digest("machines", rows, 40)
    assert len(d["rows"]) == 15 and d["truncated"] is True


# ---------------- A2: tool đọc trả thêm _view / _llm (giữ khoá cũ)

def _fake_machines(n, dept="LASER DRILLING", pic="hainv"):
    due = domain.parse_date("2027-06-01")            # tương lai xa → Start calibration
    return [{"machineId": f"M{i:03d}", "machineName": f"Máy {i}", "model": "X",
             "status": "Active", "calibrationStatus": "Start calibration",
             "nextCalibration": due, "inspectCycle": 6, "departmentId": dept, "pic": pic}
            for i in range(n)]


def _tb_with(monkeypatch, tables, rows_to_model=40):
    monkeypatch.setattr(config, "ROWS_TO_MODEL", rows_to_model)
    from fakes import FakeClient
    from domain.msm.tools import Toolbox
    return Toolbox(FakeClient(tables, username="admin"), kb=object())


def test_search_machines_view_and_llm_from_full_list(monkeypatch):
    tb = _tb_with(monkeypatch, {"MSM_MACHINE_GET_001": _fake_machines(45)})
    out = tb.call("search_machines", {})
    assert out["count"] == 45
    assert len(out["machines"]) == 40                 # cắt ROWS_TO_MODEL như cũ
    assert out["truncated"] is True and out["source"] == "MSM_MACHINE_GET_001"
    v = out["_view"]
    assert v["kind"] == "table" and v["total"] == 45
    assert v["columns"] == views.COLUMNS["machines"]
    assert len(v["rows"]) == 15
    with export.path_for(v["export_id"]).open(encoding="utf-8-sig", newline="") as f:
        assert len(list(csv.reader(f))) == 46         # header + đủ 45 dòng
    assert out["_llm"]["total"] == 45


def test_search_machines_llm_under_6000_chars(monkeypatch):
    """200 máy giả → bản gửi LLM (_llm) vẫn < 6.000 ký tự."""
    tb = _tb_with(monkeypatch, {"MSM_MACHINE_GET_001": _fake_machines(200)})
    out = tb.call("search_machines", {})
    s = json.dumps(out["_llm"], ensure_ascii=False)
    assert len(s) < 6000, len(s)


def test_calibration_plan_view_and_truncated(monkeypatch):
    due = domain.parse_date("2026-11-15")
    rows = [{"machineId": f"M{i:03d}", "machineName": f"Máy {i}", "departmentName": "PD",
             "pic": "hainv", "status": "Active", "calibrationStatus": "In progress",
             "nextCalibrationHistory": due} for i in range(45)]
    tb = _tb_with(monkeypatch, {"MSM_MACHINE_CALIB_JUDGE_GET_003": rows})
    out = tb.call("get_calibration_plan", {"month": "2026-11"})
    assert out["count"] == 45
    assert len(out["items"]) == 40 and out["truncated"] is True
    assert out["_view"]["total"] == 45 and out["_view"]["columns"] == views.COLUMNS["plan"]
    assert out["_llm"]["total"] == 45


def test_msa_plan_view_and_truncated(monkeypatch):
    rows = [{"machineId": f"M{i:03d}", "object": "dim", "year": 2026,
             "planDateUnix": "", "resultDateUnix": ""} for i in range(45)]
    tb = _tb_with(monkeypatch, {"MSA_JUDGE_GET_001": rows})
    out = tb.call("get_msa_plan", {"year": 2026})
    assert out["count"] == 45
    assert len(out["items"]) == 40 and out["truncated"] is True
    assert out["_view"]["columns"] == views.COLUMNS["msa"] and out["_view"]["total"] == 45


def test_find_person_view(monkeypatch):
    users = [{"userName": "hainv", "fullName": "Nguyễn Văn Hải", "email": "h1@x.vn", "divisionName": "PD"},
             {"userName": "haitt", "fullName": "Trần Thị Hải", "email": "h2@x.vn", "divisionName": "QA"}]
    tb = _tb_with(monkeypatch, {"SLM_USER_GET_001": users})
    out = tb.call("find_person", {"query": "hai"})
    assert out["count"] == 2
    assert out["_view"]["kind"] == "table" and out["_view"]["columns"] == views.COLUMNS["people"]
    assert out["_view"]["total"] == 2
    assert out["_llm"]["total"] == 2


def test_daily_digest_view_merges_groups(monkeypatch, clock):
    overdue = domain.parse_date("2026-10-01")
    soon = domain.parse_date("2026-11-20")
    tables = {
        "MSM_MACHINE_GET_001": [
            {"machineId": "M1", "machineName": "Máy 1", "status": "Active",
             "calibrationStatus": "Start calibration", "nextCalibration": overdue, "pic": "hainv", "departmentId": "D1"},
            {"machineId": "M2", "machineName": "Máy 2", "status": "Active",
             "calibrationStatus": "Start calibration", "nextCalibration": soon, "pic": "hainv"},
            {"machineId": "M3", "machineName": "Máy 3", "status": "Active",
             "calibrationStatus": "In progress", "nextCalibration": soon, "pic": "hainv"},
        ],
        "SLM_USER_GET_001": [{"userName": "hainv", "fullName": "Nguyễn Văn Hải", "email": "h@x.vn"}],
    }
    tb = _tb_with(monkeypatch, tables)
    out = tb.call("get_daily_digest", {})
    v = out["_view"]
    assert v["kind"] == "table" and v["columns"] == views.COLUMNS["machines"]
    statuses = {r[2] for r in v["rows"]}
    assert {"Overdue", "Expiring soon"} <= statuses
    assert v["total"] == out["_llm"]["total"] == len(v["rows"])
    assert out["_llm"]["by_status"]["Overdue"] == 1
    assert next(r for r in v["rows"] if r[0] == "M1")[-1] == "D1"


# ---------------- A7: tool_message / extract_view

def test_tool_message_uses_llm_digest_when_present():
    out = {"count": 2, "_llm": {"total": 2, "rows": []}, "_view": {"kind": "table"}}
    msg = views.tool_message(out)
    assert json.loads(msg) == out["_llm"]             # chỉ gửi bản gọn, không gửi cả out
    assert "_view" not in msg and "count" not in msg


def test_tool_message_small_out_full_json():
    out = {"count": 1, "items": ["a"]}
    assert json.loads(views.tool_message(out)) == out  # không _llm → JSON đầy đủ nguyên vẹn


def test_tool_message_too_large_never_cut():
    out = {"machines": [[f"M{i:03d}", "x" * 300] for i in range(50)], "count": 50}
    assert len(json.dumps(out, ensure_ascii=False)) > views.TOOL_TEXT_LIMIT
    msg = views.tool_message(out)
    parsed = json.loads(msg)                           # không cắt giữa chuỗi → parse được
    assert "spill_id" in parsed
    assert parsed["count"] == 50
    assert parsed["truncated"] is True
    assert parsed.get("error") is None


def test_extract_view_returns_view():
    v = {"kind": "table", "rows": []}
    assert views.extract_view({"_view": v, "x": 1}) == v
    assert views.extract_view({"x": 1}) is None
    assert views.extract_view("không phải dict") is None


# ---------------- A8: toolbox._cert_for(machine_id, serial=None)

def _tb_certs():
    from fakes import FakeClient
    from domain.msm.tools import Toolbox
    tb = Toolbox(FakeClient({}, username="admin"), kb=object())
    tb.add_upload("a.png", "u1", b"x", "image/png")
    return tb


def test_cert_for_serial_wins_machine_id():
    tb = _tb_certs()
    tb.uploads[0]["fields"] = {"machine_id": "M1", "serial": "X1"}
    tb.add_upload("b.png", "u2", b"x", "image/png")
    tb.uploads[1]["fields"] = {"machine_id": "M1", "serial": "X2"}
    assert tb._cert_for("M1", serial="X2") == {"machine_id": "M1", "serial": "X2"}


def test_cert_for_two_files_same_machine_ambiguous():
    tb = _tb_certs()
    tb.uploads[0]["fields"] = {"machine_id": "M1"}
    tb.add_upload("b.png", "u2", b"x", "image/png")
    tb.uploads[1]["fields"] = {"machine_id": "M1"}
    assert tb._cert_for("M1") == {"_ambiguous": ["a.png", "b.png"]}


def test_cert_for_no_match_returns_none():
    tb = _tb_certs()
    tb.uploads[0]["fields"] = {"machine_id": "M9"}
    assert tb._cert_for("M1") is None
    tb2 = _tb_certs()                                   # upload chưa có fields → bỏ qua
    assert tb2._cert_for("M1") is None


def test_cert_for_serial_no_hit_falls_back_to_machine():
    tb = _tb_certs()
    tb.uploads[0]["fields"] = {"machine_id": "M1", "serial": "X1"}
    tb.add_upload("b.png", "u2", b"x", "image/png")
    tb.uploads[1]["fields"] = {"machine_id": "M2", "serial": "X2"}
    assert tb._cert_for("M1", serial="ZZZ") == {"machine_id": "M1", "serial": "X1"}


def test_cert_for_case_insensitive():
    tb = _tb_certs()
    tb.uploads[0]["fields"] = {"machine_id": "m1", "serial": "x2"}
    assert tb._cert_for("M1", serial="X2") == {"machine_id": "m1", "serial": "x2"}


# ---------------- A6: normalize_month (domain) + áp vào tool plan/msa

def test_normalize_month(clock):
    cases = {"2026-11": "2026-11", "11/2026": "2026-11", "T11/26": "2026-11",
             "tháng 11": "2026-11", "tháng 3": "2026-03", "11": "2026-11"}
    for raw, want in cases.items():
        assert domain.normalize_month(raw) == want, raw
    for bad in ("13/2026", "abc", ""):
        with pytest.raises(ValueError):
            domain.normalize_month(bad)


def test_normalize_month_relative(clock):
    from domain.msm import rules
    assert rules.normalize_month("tháng trước") == "2026-10"
    assert rules.normalize_month("tháng này") == "2026-11"
    assert rules.normalize_month("tháng sau") == "2026-12"


def test_calibration_plan_normalizes_month_input(monkeypatch, clock):
    due = domain.parse_date("2026-11-15")
    tb2 = _tb_with(monkeypatch, {"MSM_MACHINE_CALIB_JUDGE_GET_003": [
        {"machineId": "M1", "machineName": "Máy 1", "nextCalibrationHistory": due},
        {"machineId": "M2", "machineName": "Máy 2",
         "nextCalibrationHistory": domain.parse_date("2026-12-01")}]})
    out = tb2.call("get_calibration_plan", {"month": "11/2026"})
    assert out["month"] == "2026-11" and out["count"] == 1
    assert tb2.call("get_calibration_plan", {"month": "T11/26"})["count"] == 1
    assert tb2.call("get_calibration_plan", {"month": "13/2026"})["error"] == "VALIDATION"


def test_msa_plan_accepts_year_string(monkeypatch, clock):
    rows = [{"machineId": "M1", "object": "dim", "year": 2026, "planDateUnix": "", "resultDateUnix": ""}]
    tb2 = _tb_with(monkeypatch, {"MSA_JUDGE_GET_001": rows})
    assert tb2.call("get_msa_plan", {"year": "26"})["count"] == 1
    assert tb2.call("get_msa_plan", {"year": "2026"})["count"] == 1
    assert tb2.call("get_msa_plan", {"year": 2026})["count"] == 1
    assert tb2.call("get_msa_plan", {"year": "năm nay"})["count"] == 1
    assert tb2.call("get_msa_plan", {"year": "nam nay"})["count"] == 1
    assert tb2.call("get_msa_plan", {"year": "  NĂM NAY  "})["count"] == 1
    assert tb2.call("get_msa_plan", {"year": "năm nay?"})["count"] == 1
    assert tb2.call("get_msa_plan", {"year": "abc"})["error"] == "VALIDATION"
