"""Read tools over a fake SPC client. All data here is invented."""
from __future__ import annotations

import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from src.integrations.spc.client import SpcError
from src.integrations.spc.tools import TOOLS

UNSUPPORTED = "Chưa hỗ trợ loại biểu đồ của line này."
PRIVATE = ("CreateUserID", "CreateIP", "EditUserID", "EditIP", "Note", "Editor_Id",
           "Editor_Name", "ListNote")


def private() -> dict:
    return {key: "SECRET" for key in PRIVATE}


class Fake:
    def __init__(self, type_rsmr="R", values=(1.5, 2.5), rows=None, usl=0, cl=0, lsl=0,
                 warnings=None, error=False, lock=("0",)):
        self.calls: list[tuple] = []
        self.type_rsmr = type_rsmr
        self.values = list(values)
        self.rows = rows
        self.limits = {"USL": usl, "CL": cl, "LSL": lsl}
        self.warnings = warnings or {}
        self.error = error
        self.lock = lock

    def _call(self, *call):
        self.calls.append(call)
        if self.error:
            raise SpcError("SPC request failed")

    def link_checksheets(self):
        self._call("link_checksheets")
        row = {"CATEGORY_ID": "025001", "CATEGORY_NAME": "Đường kính trục",
               "Inspection_Item": "Độ dày", **private()}
        other = {"CATEGORY_ID": "025003", "CATEGORY_NAME": "Line thử",
                 "Inspection_Item": "Khối lượng", **private()}
        return [row, dict(row), other]

    def main(self, line, month):
        self._call("main", line, month)
        return {"Data_Master": {
            "TypeRSMR": self.type_rsmr, "Category_Name": "Line thử", "Dep_Name": "Bộ phận A",
            "Inspection_Item": "Độ dày", "Control_Chart": "all", "CheckList": "YYYYYYYY",
            **self.limits,
            "UCL_Xbar": 4, "LCL_Xbar": 1.5, "Cpk": 0, "Cp": 0, "Cpm": 0, "Ppk": 0, "Pp": 0,
            "Error": [private()], **private(), **self.warnings}, **private()}

    def data(self, line, month):
        self._call("data", line, month)
        if self.rows is not None:
            return self.rows
        return [{"Values": value, "Date": "05/12/2026", "NUMBER_OF_TIMES": 1, "InOrder": i,
                 "Lot_Id": "LOT-A", "Machine_Id": "M01", "APN": "APN-1", "Layer": "L1",
                 "USL": 9, "LSL": 1, "CL": 5, **private()}
                for i, value in enumerate(self.values)]

    def x_chart(self, line):
        self._call("x_chart", line)
        return {"Data": [{"Date": "2026-12-05", "Values": 2.0, "InOrder": 1,
                          "Lot_No": "LOT-A", "Label": "x", **private()},
                         "SECRET", None, ["SECRET"]],
                **self.limits, "Control_Chart": "all", **private()}

    def machines(self, line):
        self._call("machines", line)
        return [{"Machine_Id": "M01", "Machine_Name": "Máy ép 1", **private()}]

    def apns(self, line):
        self._call("apns", line)
        return [{"Apn": "APN-1", **private()}]

    def lots(self, line):
        self._call("lots", line)
        return [{"Lot_Id": "LOT-A", **private()}]

    def machine_lock(self, machine_id):
        self._call("machine_lock", machine_id)
        return list(self.lock) if isinstance(self.lock, tuple) else self.lock


ALL_CALLS = [
    ("find_line", {"keyword": "line"}),
    ("get_line_summary", {"line": "025001"}),
    ("get_measurements", {"line": "025001", "month": "2026-12"}),
    ("get_trend", {"line": "025001"}),
    ("get_line_resources", {"line": "025001"}),
    ("check_lock", {"machine_id": "M01"}),
]


def call(name, fake=None, **args):
    return TOOLS[name]["fn"](client=fake if fake is not None else Fake(), **args)


def test_registry_shape():
    assert list(TOOLS) == [name for name, _ in ALL_CALLS]
    for name, entry in TOOLS.items():
        assert entry["name"] == name and entry["description"] and callable(entry["fn"])
        assert entry["parameters"]["type"] == "object"


@pytest.mark.parametrize("name,args", ALL_CALLS)
def test_no_private_fields_leak(name, args):
    fake = Fake(warnings={"Warning_1_1_Xbar": "Có"})
    assert "SECRET" not in json.dumps(call(name, fake, **args))


def test_output_keys():
    keys = {name: set(call(name, **args)) for name, args in ALL_CALLS}
    assert keys["find_line"] == {"total", "lines", "note"}
    assert keys["get_line_summary"] == {"line", "name", "inspection_item", "department",
                                        "chart", "limits", "capability", "capability_note",
                                        "note"}
    assert keys["get_measurements"] == {"line", "month", "total", "without_value",
                                        "min", "max", "rows"}
    assert keys["get_trend"] == {
        "line", "chart", "limits", "from", "to", "point_count", "without_value", "min", "max",
        "points"}
    assert keys["get_line_resources"] == {"line", "machines", "apns", "lots"}
    assert keys["check_lock"] == {"machine_id", "message"}


def test_measurement_row_fields():
    row = call("get_measurements", Fake(values=[2.0]), line=" 025001 ")["rows"][0]
    assert row == {"date": "2026-12-05", "run": 1, "order": 0, "value": 2.0,
                   "lot": "LOT-A", "machine": "M01", "apn": "APN-1", "layer": "L1"}


def test_measurements_have_no_limits():
    out = call("get_measurements", line="025001", month="2026-12")
    assert not {"usl", "lsl", "cl", "limits"} & set(out)


@pytest.mark.parametrize("line", ["25001", 25001, "025001 OR 1", "", None, "０２５００１"])
def test_bad_line_makes_no_call(line):
    for name in ("get_line_summary", "get_measurements", "get_trend", "get_line_resources"):
        fake = Fake()
        assert call(name, fake, line=line) == {"error": "BAD_ARGS"}
        assert fake.calls == []


@pytest.mark.parametrize("month", ["2026-13", "2026-1", "12/2026", 202612, None])
def test_bad_month_makes_no_call(month):
    fake = Fake()
    assert call("get_measurements", fake, line="025001", month=month) == {"error": "BAD_ARGS"}
    assert fake.calls == []


@pytest.mark.parametrize("name,args", [("find_line", {"keyword": "  "}),
                                       ("find_line", {"keyword": 5}),
                                       ("get_measurements", {"line": "025001", "lot": 5})])
def test_bad_text_argument_makes_no_call(name, args):
    fake = Fake()
    assert call(name, fake, **args) == {"error": "BAD_ARGS"}
    assert fake.calls == []


@pytest.mark.parametrize("name", ["get_line_summary", "get_measurements", "get_trend"])
def test_empty_month_means_current_month_in_vietnam(name):
    fake = Fake()
    call(name, fake, line="025001")
    now = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).strftime("%Y-%m")
    assert fake.calls[0] == ("main", "025001", now)


@pytest.mark.parametrize("name", ["get_line_summary", "get_measurements", "get_trend"])
@pytest.mark.parametrize("type_rsmr", ["P", ["R"]])
def test_p_line_returns_no_numbers(name, type_rsmr):
    fake = Fake(type_rsmr=type_rsmr)
    out = call(name, fake, line="025002")
    assert out == {"line": "025002", "supported": False, "message": UNSUPPORTED}
    assert [c[0] for c in fake.calls] == ["main"]


@pytest.mark.parametrize("name,args", ALL_CALLS)
def test_source_error_is_unavailable(name, args):
    assert call(name, Fake(error=True), **args) == {"error": "UNAVAILABLE"}


def test_empty_month():
    out = call("get_measurements", Fake(rows=[]), line="025001", month="2026-01")
    assert out == {"line": "025001", "month": "2026-01", "total": 0, "rows": [],
                   "not_found": "Line 025001, tháng 2026-01: không có số đo."}


def test_blank_values_excluded():
    out = call("get_measurements", Fake(values=[2.0, "", None, 4.0]), line="025001")
    assert (out["total"], out["without_value"], out["min"], out["max"]) == (4, 2, 2.0, 4.0)


def test_no_values_at_all():
    out = call("get_measurements", Fake(values=["", None]), line="025001")
    assert (out["total"], out["without_value"], out["min"], out["max"]) == (2, 2, None, None)


def test_large_month_is_bounded():
    out = call("get_measurements", Fake(values=[1.0] * 5000), line="025001")
    assert out["total"] == 5000 and len(out["rows"]) == 30
    assert len(json.dumps(out, ensure_ascii=False)) < 12000


def test_rows_are_newest_first_and_bad_dates_last():
    rows = [{"Date": date, "NUMBER_OF_TIMES": run, "InOrder": order, "Values": 1}
            for date, run, order in [("x", 9, 9), ("30/11/2026", 2, 1), ("01/12/2026", 1, 1),
                                     ("01/12/2026", 1, 2), (None, 1, 1), ("01/12/2026", 2, 1)]]
    out = call("get_measurements", Fake(rows=rows), line="025001")["rows"]
    assert [(r["date"], r["run"], r["order"]) for r in out[:4]] == [
        ("2026-12-01", 2, 1), ("2026-12-01", 1, 2), ("2026-12-01", 1, 1), ("2026-11-30", 2, 1)]
    assert [r["date"] for r in out[4:]] == [None, None]


def test_lot_filter_applies_before_totals():
    rows = [{"Lot_Id": " LOT-A ", "Values": 1}, {"Lot_Id": "LOT-AB", "Values": 7},
            {"Lot_Id": None, "Values": 9}]
    out = call("get_measurements", Fake(rows=rows), line="025001", lot=" LOT-A ")
    assert (out["total"], out["min"], out["max"]) == (1, 1, 1)
    none = call("get_measurements", Fake(rows=rows), line="025001", month="2026-12", lot="Z")
    assert none == {"line": "025001", "month": "2026-12", "total": 0, "rows": [],
                    "not_found": "Line 025001, tháng 2026-12, LOT Z: không có số đo."}


def test_unexpected_nested_values_are_dropped():
    bad = {"CreateUserID": "SECRET"}
    rows = [{key: bad for key in ("Date", "NUMBER_OF_TIMES", "InOrder", "Values", "Lot_Id",
                                  "Machine_Id", "APN", "Layer")}]
    out = call("get_measurements", Fake(rows=rows), line="025001")
    assert "SECRET" not in json.dumps(out)
    assert set(out["rows"][0].values()) == {None}


def test_zero_rules():
    out = call("get_line_summary", line="025001")
    assert out["capability"] == dict.fromkeys(("cpk", "cp", "cpm", "ppk", "pp"),
                                              "chưa có giá trị")
    assert out["limits"] == "chưa cấu hình"
    assert call("get_trend", line="025001")["limits"] == "chưa cấu hình"


def test_summary_values():
    out = call("get_line_summary", Fake(usl=5, cl=3, lsl=1), line="025001")
    assert out["limits"] == {"usl": 5, "cl": 3, "lsl": 1, "ucl": 4, "lcl": 1.5}
    assert (out["name"], out["department"], out["chart"]) == ("Line thử", "Bộ phận A", "R")


def test_summary_claims_no_month():
    out = call("get_line_summary", line="025001")
    assert "month" not in out
    assert out["note"] == ("Giới hạn, chỉ số năng lực và kết quả kiểm tra quy tắc "
                           "không tách theo tháng.")
    assert "month" not in TOOLS["get_line_summary"]["parameters"]["properties"]


@pytest.mark.parametrize("name", ["get_line_summary", "get_trend"])
@pytest.mark.parametrize("type_rsmr", ["R", "S", "MR"])
def test_chart_is_the_line_type(name, type_rsmr):
    assert call(name, Fake(type_rsmr=type_rsmr), line="025001")["chart"] == type_rsmr


@pytest.mark.parametrize("type_rsmr", ["R", "S", "MR"])
def test_rule_checks_keep_only_charts_of_the_line(type_rsmr):
    warnings = {f"Warning_1_1_{chart}": "Có" for chart in ("Xbar", "R", "S", "MR")}
    warnings["Warning_5_2_3Xbar"] = "Có"
    warnings["Warning_Excel_0_PointOver_USL_LSL"] = "Có"
    out = call("get_line_summary", Fake(type_rsmr=type_rsmr, warnings=warnings), line="025001")
    rule = "1 điểm ngoài giới hạn kiểm soát 3σ"
    assert [c["rule"] for c in out["rule_checks"]] == [
        f"{rule} (Xbar)", f"{rule} ({type_rsmr})",
        "2 trong 3 điểm liên tiếp giữa giới hạn và 2σ (Xbar)", "Điểm vượt USL/LSL"]


def test_single_zero_lsl_is_kept():
    out = call("get_trend", Fake(usl=5, cl=2.5, lsl=0), line="025001")
    assert out["limits"] == {"usl": 5, "cl": 2.5, "lsl": 0}


def test_trend_skips_unexpected_elements():
    out = call("get_trend", line="025001")
    assert out["points"] == [{"date": "2026-12-05", "value": 2.0, "order": 1, "lot": "LOT-A"}]


def test_trend_keeps_latest_points():
    class Long(Fake):
        def x_chart(self, line):
            return {"Data": [{"Date": f"2026-{m:02d}-{d:02d}", "Values": d}
                             for m in (11, 10) for d in range(1, 29)]}

    points = call("get_trend", Long(), line="025001")["points"]
    assert len(points) == 31
    assert (points[0]["date"], points[-1]["date"]) == ("2026-10-26", "2026-11-28")


def test_rule_checks():
    out = call("get_line_summary", Fake(warnings={
        "Warning_1_1_Xbar": "Có", "Warning_1_1_XbarType": "SECRET", "Warning_2_9_R": "",
        "Warning_5_2_3Xbar": "Không", "Warning_Excel_0_PointOver_USL_LSL": "Có",
        "Warning_3_6_MR": None}), line="025001")
    assert out["rule_checks"] == [
        {"rule": "1 điểm ngoài giới hạn kiểm soát 3σ (Xbar)", "result": "Có"},
        {"rule": "2 trong 3 điểm liên tiếp giữa giới hạn và 2σ (Xbar)", "result": "Không"},
        {"rule": "Điểm vượt USL/LSL", "result": "Có"}]


def test_rule_checks_absent_when_all_blank():
    out = call("get_line_summary", Fake(warnings={"Warning_1_1_Xbar": " "}), line="025001")
    assert "rule_checks" not in out


@pytest.mark.parametrize("keyword", ["duong kinh", "ĐƯỜNG KÍNH", "do day", "025001"])
def test_find_line_ignores_case_and_accents(keyword):
    out = call("find_line", keyword=keyword)
    assert out["total"] == 1
    assert out["lines"] == [{"line": "025001", "name": "Đường kính trục",
                             "inspection_item": "Độ dày"}]
    assert out["note"] == "Chỉ gồm các line có liên kết checksheet."


def test_find_line_is_bounded():
    class Many(Fake):
        def link_checksheets(self):
            return [{"CATEGORY_ID": f"{i:06d}", "CATEGORY_NAME": "Line"} for i in range(50)]

    out = call("find_line", Many(), keyword="line")
    assert out["total"] == 50 and len(out["lines"]) == 20


def test_line_resources():
    assert call("get_line_resources", line="025001") == {
        "line": "025001", "machines": [{"machine_id": "M01", "name": "Máy ép 1"}],
        "apns": ["APN-1"], "lots": ["LOT-A"]}


def test_line_resources_are_bounded_and_say_so():
    class Many(Fake):
        def lots(self, line):
            return [{"Lot_Id": f"LOT-{i:05d}"} for i in range(2000)]

    out = call("get_line_resources", Many(), line="025001")
    assert len(out["lots"]) == 50 and "lots: 2000" in out["note"]
    assert len(json.dumps(out, ensure_ascii=False)) < 12000


def test_lock_status_zero_means_no_lock_recorded():
    fake = Fake(lock=("0",))
    out = call("check_lock", fake, machine_id=" M_0.1-a ")
    assert out == {"machine_id": "M_0.1-a",
                   "message": "SPC không ghi nhận khoá cho máy này."}
    assert fake.calls == [("machine_lock", "M_0.1-a")]


def test_lock_status_blank_means_machine_not_found():
    assert call("check_lock", Fake(lock=("",)), machine_id="M99") == {
        "machine_id": "M99", "total": 0, "message": "Không tìm thấy máy trên SPC.",
        "not_found": "Không tìm thấy máy M99 trên SPC. "
                     "Không được hiểu là máy không bị khoá."}


@pytest.mark.parametrize("value", ["1", "00", " 0", "0 ", " ", "SECRET"])
def test_unseen_lock_value_is_reported_as_unknown(value):
    assert call("check_lock", Fake(lock=(value,)), machine_id="M01") == {
        "machine_id": "M01",
        "message": "Chưa xác định được trạng thái khoá của máy. Hãy kiểm tra trên web SPC."}


@pytest.mark.parametrize("lock", [(), ("0", "1"), (0,), (None,), (["0"],), ({},),
                                  "0", None, {"0": "0"}])
def test_unexpected_lock_shape_is_unavailable(lock):
    assert call("check_lock", Fake(lock=lock), machine_id="M01") == {"error": "UNAVAILABLE"}


@pytest.mark.parametrize("machine_id", ["", "  ", "M" * 33, "M 01", "M01&x=1", "M/01",
                                        "máy1", "Ｍ０１", 1, None])
def test_bad_machine_id_makes_no_call(machine_id):
    fake = Fake()
    assert call("check_lock", fake, machine_id=machine_id) == {"error": "BAD_ARGS"}
    assert fake.calls == []


def test_longest_machine_id_is_accepted():
    assert call("check_lock", machine_id="M" * 32)["machine_id"] == "M" * 32


def test_lock_tool_takes_only_a_machine_id():
    parameters = TOOLS["check_lock"]["parameters"]
    assert list(parameters["properties"]) == parameters["required"] == ["machine_id"]


RULE_1 = "1 điểm ngoài giới hạn kiểm soát 3σ"
OFF = "không bật kiểm tra"
RULE_KEYS = ("Warning_1_1_Xbar", "Warning_2_9_Xbar", "Warning_3_6_Xbar", "Warning_4_14_Xbar",
             "Warning_5_2_3Xbar", "Warning_6_4_5_Xbar", "Warning_7_15_Point_Xbar",
             "Warning_8_8_Point_Xbar")


@pytest.mark.parametrize("position", range(8))
def test_checklist_position_switches_one_rule(position):
    check_list = "N" * position + "Y" + "N" * (7 - position)
    warnings = {**dict.fromkeys(RULE_KEYS, "OK"), "CheckList": check_list}
    checks = call("get_line_summary", Fake(warnings=warnings), line="025001")["rule_checks"]
    xbar = [c["result"] for c in checks if c["rule"].endswith("(Xbar)")]
    assert xbar == [OFF] * position + ["OK"] + [OFF] * (7 - position)


def test_switched_off_rules_are_not_ok():
    warnings = {"CheckList": "NYNNNNNN", "Warning_1_1_Xbar": "OK", "Warning_1_1_R": "OK",
                "Warning_2_9_R": "OK", "Warning_Excel_0_PointOver_USL_LSL": "OK"}
    out = call("get_line_summary", Fake(warnings=warnings), line="025001")
    results = {c["rule"]: c["result"] for c in out["rule_checks"]}
    assert results[f"{RULE_1} (Xbar)"] == results[f"{RULE_1} (R)"] == OFF
    assert results["9 điểm liên tiếp cùng một phía đường trung tâm (R)"] == "OK"
    assert results["Điểm vượt USL/LSL"] == "OK"
    assert not [rule for rule in results if rule.endswith(("(S)", "(MR)"))]
    assert "rule_checks_note" not in out


@pytest.mark.parametrize("check_list", [None, "", "YYYY", "YYYYYYYYY", "YYYYNNNX",
                                        "yyyynnnn", " YYYYNNNN", "YYYYNNNN\n", 11111111])
def test_unreadable_checklist_omits_rules_1_to_8(check_list):
    warnings = {**dict.fromkeys(RULE_KEYS, "OK"), "CheckList": check_list,
                "Warning_Excel_0_PointOver_USL_LSL": "OK"}
    out = call("get_line_summary", Fake(warnings=warnings), line="025001")
    assert out["rule_checks"] == [{"rule": "Điểm vượt USL/LSL", "result": "OK"}]
    assert out["rule_checks_note"] == ("Không đọc được cấu hình quy tắc cảnh báo của line "
                                       "nên không nêu kết quả quy tắc 1 đến 8.")


def test_missing_capability_says_check_the_web():
    out = call("get_line_summary", line="025001")
    assert out["capability_note"] == ("API này không trả chỉ số; web SPC có thể có giá trị, "
                                      "hãy kiểm tra trên web.")

    class Full(Fake):
        def main(self, line, month):
            master = super().main(line, month)["Data_Master"]
            master.update(Cpk=1, Cp=1, Cpm=1, Ppk=1, Pp=1)
            return {"Data_Master": master}

    assert "capability_note" not in call("get_line_summary", Full(), line="025001")


def test_control_limits_are_labelled_xbar():
    out = call("get_line_summary", Fake(usl=5, cl=3, lsl=1), line="025001")
    assert out["limits_note"] == ("ucl/lcl là giới hạn kiểm soát của biểu đồ Xbar, "
                                  "không dùng cho biểu đồ R, S, MR.")
    assert "limits_note" not in call("get_line_summary", line="025001")


def test_cut_measurements_say_so():
    rows = [{"Date": f"{day:02d}/12/2026", "Values": 1} for day in range(1, 32)]
    rows += [{"Date": "01/11/2026", "Values": 1}]
    out = call("get_measurements", Fake(rows=rows), line="025001", month="2026-12")
    assert out["note"] == ("Chỉ hiển thị 30/32 dòng mới nhất; "
                           "dòng cũ nhất đang hiển thị ngày 2026-12-02.")
    assert "note" not in call("get_measurements", Fake(values=[1] * 30), line="025001")


def test_cut_measurements_without_dates_say_so():
    out = call("get_measurements", Fake(rows=[{"Values": 1}] * 31), line="025001")
    assert out["note"] == "Chỉ hiển thị 30/31 dòng mới nhất."


def test_cut_line_list_says_so():
    class Many(Fake):
        def link_checksheets(self):
            return [{"CATEGORY_ID": f"{i:06d}", "CATEGORY_NAME": "Line"} for i in range(21)]

    assert call("find_line", Many(), keyword="line")["note"] == (
        "Chỉ gồm các line có liên kết checksheet. Chỉ hiển thị 20/21 line.")


def test_find_line_without_match_says_what_was_searched():
    out = call("find_line", keyword="zzz")
    assert out["not_found"] == ("Chỉ tìm trong các line có liên kết checksheet; "
                                "line không liên kết không được tìm.")
    assert "not_found" not in call("find_line", keyword="line")


def test_trend_states_its_period():
    class Spread(Fake):
        def x_chart(self, line):
            return {"Data": [{"Date": date, "Values": 1}
                             for date in ("2026-11-28", "bad", "2026-10-02")]}

    out = call("get_trend", Spread(), line="025001")
    assert (out["from"], out["to"]) == ("2026-10-02", "2026-11-28")


def test_trend_without_dates_has_no_period():
    class Empty(Fake):
        def x_chart(self, line):
            return {"Data": []}

    assert not {"from", "to"} & set(call("get_trend", Empty(), line="025001"))


@pytest.mark.parametrize("name", ["get_line_summary", "get_measurements", "get_trend"])
@pytest.mark.parametrize("type_rsmr", ["", "  ", None, "missing"])
def test_blank_chart_type_is_undetermined(name, type_rsmr):
    class Blank(Fake):
        def main(self, line, month):
            master = super().main(line, month)["Data_Master"]
            if type_rsmr == "missing":
                del master["TypeRSMR"]
            return {"Data_Master": master}

    fake = Blank(type_rsmr=type_rsmr)
    assert call(name, fake, line="025002") == {
        "line": "025002", "supported": False,
        "message": "Không xác định được loại biểu đồ của line: hãy kiểm tra lại mã line, "
                   "hoặc đây có thể là line biểu đồ P (chưa hỗ trợ)."}
    assert [c[0] for c in fake.calls] == ["main"]


def test_cut_resources_are_not_claimed_newest():
    class Many(Fake):
        def lots(self, line):
            return [{"Lot_Id": f"LOT-{i:05d}"} for i in range(51)]

    assert "không nhất thiết là mục mới nhất" in call(
        "get_line_resources", Many(), line="025001")["note"]


@pytest.mark.parametrize("raw,shown", [
    (0.10000000149011612, 0.1), (0.07999999821186066, 0.08), (0.05999999865889549, 0.06),
    (1.2999999523162842, 1.3), (-0.699999988079071, -0.7), (1234.5677490234375, 1234.5677),
    # Already exact, or more precise than single precision: never altered.
    (0.1, 0.1), (1.5, 1.5), (0, 0), (52, 52), (0.123456789012, 0.123456789012),
    (123456.789012, 123456.789012), (1e300, 1e300),
])
def test_single_precision_noise_is_removed(raw, shown):
    """``SPC_X_Chart`` sends 0.1 as 0.10000000149011612; ``SPC_Main`` sends 0.1."""
    assert call("get_trend", Fake(usl=raw, cl=5, lsl=1), line="025001")["limits"]["usl"] == shown
    rows = call("get_measurements", Fake(values=[raw]), line="025001")
    assert rows["rows"][0]["value"] == rows["min"] == rows["max"] == shown


def test_trend_counts_the_points_it_shows():
    """The model miscounted a 31-point list, so the tool states count, min and max."""
    class Chart(Fake):
        def x_chart(self, line):
            return {"Data": [{"Date": f"2026-12-{day:02d}", "Values": value, "InOrder": 1}
                             for day, value in ((1, 2.0), (2, None), (3, 3.5))]}

    out = call("get_trend", Chart(), line="025001")
    assert (out["point_count"], out["without_value"], out["min"], out["max"]) == (3, 1, 2.0, 3.5)
    assert out["point_count"] == len(out["points"])


def test_trend_count_follows_the_cut_list():
    class Long(Fake):
        def x_chart(self, line):
            return {"Data": [{"Date": "2026-12-01", "Values": i, "InOrder": i} for i in range(40)]}

    out = call("get_trend", Long(), line="025001")
    assert (out["point_count"], out["min"], out["max"]) == (31, 9, 39) and len(out["points"]) == 31
