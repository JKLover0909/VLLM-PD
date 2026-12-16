import pytest

from conftest import MID
from domain.msm import actions
from domain.msm.actions import ValidationError
import inspect
from domain.msm import forms
from domain.msm.tools import REGISTRY


@pytest.mark.parametrize("kind", forms.FORM_KINDS)
def test_schema_names_match_tool_params(kind):
    names = {f["name"] for f in forms.form_schema(kind)["fields"]}
    tools = {forms.KIND_TOOL[kind]} | ({"propose_activate"} if kind == "change_status" else set())
    params = set().union(*(inspect.signature(REGISTRY[t].fn).parameters for t in tools)) - {"tb", "kw"}
    if kind == "create_machine":
        params = set(REGISTRY["propose_create_machine"].params)
    assert names - {"status"} <= params | {"status"}

def test_form_select_labels_are_vietnamese_and_values_remain_api_values():
    status = next(f for f in forms.form_schema("change_status")["fields"] if f["name"] == "status")
    assert status["options"] == ["Scrap", "Broken", "Unused", "Active"]
    assert status["option_labels"] == {"Scrap": "Thanh lý", "Broken": "Hỏng",
                                       "Unused": "Không dùng", "Active": "Đang dùng"}
    model = next(f for f in forms.form_schema("create_machine")["fields"] if f["name"] == "model")
    assert model["label"] == "Kiểu máy (model)"
    calibration = next(f for f in forms.form_schema("create_machine")["fields"]
                       if f["name"] == "need_calibration")
    assert calibration["option_labels"] == {"Y": "Có", "N": "Không"}

def test_step_errors_translate_known_and_unknown_codes():
    from test_chainlit_helpers import chainlit_ui
    assert chainlit_ui.STEP_ERROR["VALIDATION"] == "Thiếu hoặc sai dữ liệu"
    assert chainlit_ui.STEP_ERROR["DUPLICATE"] == "Bỏ qua (đã gọi)"
    assert chainlit_ui.STEP_ERROR.get("UNEXPECTED", "Lỗi") == "Lỗi"


def test_extract_form_from_validation(tb):
    out = tb.call("propose_judge", {"machine_id": MID, "effective": "N"})
    form = forms.extract_form("propose_judge", out)
    assert form["kind"] == "judge"
    assert form["initial"]["effective"] == "N" and form["initial"]["machine_id"] == MID
    assert "reschedule_date" in form["errors"]


def test_extract_form_none_for_reads_and_success(tb):
    assert forms.extract_form("get_overview", tb.call("get_overview", {})) is None
    assert forms.extract_form("propose_judge", {"action_id": "a1"}) is None
    assert forms.extract_form("propose_judge", "not a dict") is None


def test_suggest_machine_id(tb):
    tb._ids = ["May9", "May11", "HA-06-01", "HA-06-09", "X"]
    assert tb.call("suggest_machine_id", {"like": "May3"})["suggested"] == "May12"
    assert tb.call("suggest_machine_id", {"like": "HA-06-01"})["suggested"] == "HA-06-10"
    assert tb.call("suggest_machine_id", {"like": "X"})["suggested"] == "X1"


def test_prepare_form_like_machine(tb):
    out = tb.call("prepare_form", {"kind": "create_machine", "like_machine_id": MID})
    form = out["form"]
    assert form["kind"] == "create_machine" and form["schema"]["title"] == "Thêm thiết bị"
    assert form["initial"]["machine_name"] == "Máy thử"
    assert form["initial"]["machine_id"] != MID and "serial_number" not in form["initial"]


def test_new_form_tools_are_read_only():
    from domain.msm.tools import WRITE_TOOLS
    assert {"suggest_machine_id", "prepare_form"}.isdisjoint(WRITE_TOOLS) and len(WRITE_TOOLS) == 9

def test_prepare_form_description_limits_to_write_requests():
    assert "KHÔNG dùng khi người dùng chỉ hỏi" in REGISTRY["prepare_form"].description


def test_create_machine_required_matches_required_new():
    req = [f["name"] for f in forms.form_schema("create_machine")["fields"] if f["required"]]
    snake = ["machine_id", "machine_name", "model", "serial_number", "pic", "project_name",
             "department_id", "spec", "precision", "maker", "applied_standard", "need_calibration"]
    assert req == snake


def test_to_tool_args_drops_unknown_keys():
    tool, args = forms.to_tool_args("record_calibration", {
        "machine_id": "M1", "calibration_unit": "VMI", "calibration_date": "2026-11-15",
        "calib_attachment": "/evil", "kind": "judge", "note": ""})
    assert tool == "propose_record_calibration"
    assert args == {"machine_id": "M1", "calibration_unit": "VMI", "calibration_date": "2026-11-15",
                    "attach_uploaded_as": "none"}


def test_to_tool_args_casts_and_routes_activate():
    tool, args = forms.to_tool_args("change_status", {"machine_id": "M1", "status": "Active",
                                                      "need_calibration": "Y", "next_calibration": "2026-12-01",
                                                      "inspect_cycle": "12"})
    assert (tool, args) == ("propose_activate", {"machine_id": "M1", "need_calibration": "Y",
                                                 "next_calibration": "2026-12-01", "inspect_cycle": 12})
    assert forms.to_tool_args("change_status", {"machine_id": "M1", "status": "Scrap", "inspect_cycle": "3"}) == \
        ("propose_change_status", {"machine_id": "M1", "status": "Scrap"})


def test_to_tool_args_invalid_int_has_field():
    with pytest.raises(ValidationError, match="phải là số nguyên") as exc:
        forms.to_tool_args("create_machine", {"inspect_cycle": "abc"})
    assert exc.value.field == "inspect_cycle"


def test_update_machine_schema_and_prefill():
    schema = forms.form_schema("update_machine")
    assert schema["kind"] == "update_machine"
    assert schema["title"] == "Sửa thông tin thiết bị"
    assert len(schema["fields"]) == 15
    f_map = {f["name"]: f for f in schema["fields"]}
    assert f_map["machine_id"]["required"] is True
    assert f_map["machine_id"].get("readonly") is True

    fake_machine = {
        "machineId": "M01", "machineName": "May Test", "model": "Mod1", "serialNumber": "SN123",
        "pic": "nguyen.van.a", "calibrator": "JQA", "projectName": "Prj1", "departmentId": "PD",
        "spec": "0-100mm", "precision": "0.01mm", "maker": "Mitutoyo", "appliedStandard": "ISO9001",
        "inspectCycle": 12, "note": "Note text", "purpose": "Check parts",
    }
    prefilled = forms.prefill_update_machine(fake_machine)
    assert prefilled["machine_name"] == "May Test"
    assert prefilled["serial_number"] == "SN123"
    assert prefilled["calibrator"] == "JQA"
    assert prefilled["inspect_cycle"] == 12
    assert prefilled["note"] == "Note text"

    assert "serial_number" not in forms.prefill_from_machine(fake_machine)

    with pytest.raises(ValidationError) as exc:
        forms.to_tool_args("update_machine", {})
    assert exc.value.field == "machine_id"

    tool, args = forms.to_tool_args("update_machine", {"machine_id": "M01", "machine_name": "New Name",
                                                       "inspect_cycle": "6"})
    assert tool == "propose_update_machine"
    assert args == {"machine_id": "M01", "machine_name": "New Name", "inspect_cycle": 6}


def test_prefill_from_machine_drops_id_serial():
    v = forms.prefill_from_machine({"machineId": "May11", "serialNumber": "SN1", "machineName": "Thước",
                                    "departmentId": "LASER DRILLING", "appliedStandard": "JIS",
                                    "calibrationStatus": "Not due yet", "inspectCycle": 12,
                                    "nextCalibration": 1})
    assert "machine_id" not in v and "serial_number" not in v and "next_calibration" not in v
    assert v["machine_name"] == "Thước" and v["department_id"] == "LASER DRILLING"
    assert v["need_calibration"] == "Y" and v["inspect_cycle"] == 12


def test_field_errors_uses_field():
    assert forms.field_errors("judge", {"field": "reschedule_date", "message": "x"}) == {"reschedule_date": "x"}
    assert forms.field_errors("judge", {"field": None, "message": "y"}) == {"_form": "y"}


def test_initial_from_card_kinds():
    cm = {"kind": "create_machine", "params": {"m": {"machineId": "T1", "machineName": "A"}}}
    assert forms.initial_from_card(cm) == ("create_machine", {"machine_id": "T1", "machine_name": "A"})
    act = {"kind": "activate", "params": {"machine_id": "T1", "need_calibration": "N"}}
    assert forms.initial_from_card(act) == ("change_status", {"machine_id": "T1", "status": "Active",
                                                              "need_calibration": "N"})
    assert forms.initial_from_card({"kind": "archive", "params": {"machine_id": "T1"}}) is None


def test_initial_from_card_drops_none_form_values():
    kind, initial = forms.initial_from_card({"kind": "record_calibration", "params": {
        "machine_id": MID, "applied_standard": None}})
    assert kind == "record_calibration" and "applied_standard" not in initial


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    from domain.msm import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)


def test_validation_error_carries_field(client, clock):
    with pytest.raises(ValidationError) as e:
        actions.plan_change_status(client, MID, "Lost")
    assert e.value.field == "status"


def test_toolbox_validation_echoes_args_and_field(tb):
    out = tb.call("propose_judge", {"machine_id": MID, "effective": "N"})
    assert out["error"] == "VALIDATION"
    assert out["field"] == "reschedule_date"
    assert out["args"] == {"machine_id": MID, "effective": "N"}



def _with_standard(client, std="JIS B 7507"):
    client.tables["MSM_MACHINE_GET_001"][0]["appliedStandard"] = std
    return client


def test_record_calibration_requires_standard(client, clock):
    client.tables["MSM_MACHINE_GET_001"][0]["appliedStandard"] = ""
    with pytest.raises(ValidationError) as e:
        actions.plan_record_calibration(client, MID, "VMI", "2026-11-15")
    assert e.value.field == "applied_standard"
    assert "tiêu chuẩn áp dụng" in str(e.value).lower()


def test_existing_standard_still_passes(client, clock):
    pa = actions.plan_record_calibration(_with_standard(client), MID, "VMI", "2026-11-15")
    assert pa.steps[0].payload["appliedStandard"] == "JIS B 7507"


def test_preview_resolves_applied_standard_from_payload(client, clock):
    pa = actions.plan_record_calibration(_with_standard(client), MID, "VMI", "2026-11-15")
    assert pa.params["applied_standard"] is None
    assert pa.preview()["params"]["applied_standard"] == "JIS B 7507"


def test_form_standard_overrides_machine(client, clock):
    client.tables["MSM_MACHINE_GET_001"][0]["appliedStandard"] = ""
    pa = actions.plan_record_calibration(client, MID, "VMI", "2026-11-15", applied_standard="ISO 13385")
    assert pa.steps[0].payload["appliedStandard"] == "ISO 13385"
    assert pa.params["applied_standard"] == "ISO 13385"


def test_propose_record_calibration_schema_unchanged():
    from domain.msm.tools import REGISTRY
    assert "applied_standard" not in REGISTRY["propose_record_calibration"].params


def test_ambiguous_certificates_ask_choice(tb):
    _with_standard(tb.c)
    for name in ("a.png", "b.png"):
        tb.add_upload(name, f"https://files.test/{name}", b"x", "image/png")
        tb.uploads[-1]["fields"] = {"machine_id": MID, "serial": "OTHER", "calibration_unit": "VMI",
                                    "calibration_date": "2026-11-15"}
    out = tb.call("propose_record_calibration", {"machine_id": MID, "calibration_unit": "VMI",
                                                 "calibration_date": "2026-11-15"})
    assert out["error"] == "VALIDATION" and "a.png" in out["message"]
    assert tb.pending == {}


def test_serial_matched_certificate_is_used(tb):
    _with_standard(tb.c)
    for name, serial, unit in (("a.png", "OTHER", "Khác"), ("b.png", "S", "VMI")):
        tb.add_upload(name, f"https://files.test/{name}", b"x", "image/png")
        tb.uploads[-1]["fields"] = {"machine_id": MID, "serial": serial, "calibration_unit": unit,
                                    "calibration_date": "2026-11-15"}
    out = tb.call("propose_record_calibration", {"machine_id": MID, "calibration_unit": "Khác",
                                                 "calibration_date": "2026-11-15"})
    assert out.get("action_id")
    assert tb.pending[out["action_id"]].params["calibration_unit"] == "VMI"


def test_preview_params_hide_attachment_urls(client, clock):
    pa = actions.plan_record_calibration(_with_standard(client), MID, "VMI", "2026-11-15",
                                         calib_attachment="/api/file-common/download/x")
    params = pa.preview()["params"]
    assert "calib_attachment" not in params and params["has_attachment"] is True
    assert params["calibration_unit"] == "VMI"
