"""006 S4: propose_update_machine — PIC / người hiệu chuẩn (design v3 Q-M)."""
import pytest

from conftest import MID, _machine, _tables
from fakes import FakeClient
from domain.msm import actions
from domain.msm.actions import ValidationError
from domain.msm.tools import Toolbox

ROW_ID = "355"


def _client(**over):
    t = _tables()
    m_args = dict(id=ROW_ID, pic="hainv", calibrator="", departmentId="PD",
                  lastCalibration=1762300800, nextCalibration=1764547200,
                  calibrationDate=1762300800, isFirstCalibrated="N",
                  createDate="2026-01-01T00:00:00")
    m_args.update(over)
    t["MSM_MACHINE_GET_001"] = [_machine(**m_args)]
    return FakeClient(t, username="admin")


def test_update_pic_one_put_body_has_id_and_update_keys_only():
    pa = actions.plan_update_machine(_client(), MID, pic="admin")
    assert pa.kind == "update_machine" and pa.machine_id == MID
    assert [(s.api, s.verb) for s in pa.steps] == [("MSM_MACHINE_UPDATE_001", "update")]
    body = pa.steps[0].payload
    assert set(body) == set(actions.UPDATE_KEYS) and len(actions.UPDATE_KEYS) == 25
    assert body["id"] == ROW_ID and body["machineId"] == MID and body["pic"] == "admin"
    assert "calibrationDate" not in body and "createDate" not in body and "isFirstCalibrated" not in body
    assert "PIC hainv → admin" in pa.summary


def test_update_body_preserves_unix_values():
    body = actions.plan_update_machine(_client(), MID, pic="admin").steps[0].payload
    assert body["lastCalibration"] == 1762300800 and body["nextCalibration"] == 1764547200
    assert body["departmentId"] == "PD" and body["calibrator"] == ""


def test_update_add_pic_appends():
    body = actions.plan_update_machine(_client(), MID, add_pic="admin").steps[0].payload
    assert body["pic"] == "hainv,admin"


def test_update_me_maps_to_username():
    pa = actions.plan_update_machine(_client(), MID, calibrator="tôi")
    assert pa.steps[0].payload["calibrator"] == "admin"
    assert "người hiệu chuẩn (trống) → admin" in pa.summary
    assert pa.summary.endswith("(người hiệu chuẩn không hiển thị trên web MSM)")


def test_update_calibrator_free_text_lab():
    assert actions.plan_update_machine(_client(), MID, calibrator=" JQA ").steps[0].payload["calibrator"] == "JQA"


def test_update_empty_strings_are_ignored():
    pa = actions.plan_update_machine(_client(), MID, pic="", add_pic=" ", calibrator="JQA")
    body = pa.steps[0].payload
    assert body["pic"] == "hainv" and body["calibrator"] == "JQA"
    assert "PIC" not in pa.summary
    pa2 = actions.plan_update_machine(_client(), MID, pic="admin", calibrator="")
    assert pa2.steps[0].payload["pic"] == "admin" and pa2.steps[0].payload["calibrator"] == ""


def test_update_all_empty_validation():
    with pytest.raises(ValidationError, match="Cần ít nhất một trường"):
        actions.plan_update_machine(_client(), MID, pic=" ", add_pic="", calibrator="")


def test_update_no_field_validation():
    with pytest.raises(ValidationError, match="Cần ít nhất một trường"):
        actions.plan_update_machine(_client(), MID)


def test_update_no_change_validation():
    with pytest.raises(ValidationError, match="Không có gì thay đổi"):
        actions.plan_update_machine(_client(), MID, pic="hainv")


def test_update_unknown_person_validation():
    with pytest.raises(ValidationError) as e:
        actions.plan_update_machine(_client(), MID, pic="nobody-xyz")
    assert e.value.field == "pic"


def test_update_row_without_id_validation():
    t = _tables()                                   # conftest rows have no "id"
    with pytest.raises(ValidationError, match="ID dòng máy") as e:
        actions.plan_update_machine(FakeClient(t), MID, pic="admin")
    assert e.value.field == "machine_id"


def test_update_unknown_machine_validation():
    with pytest.raises(ValidationError, match="Không tìm thấy thiết bị"):
        actions.plan_update_machine(_client(), "NOPE-1", pic="admin")


def test_update_replan_fingerprint_stable():
    c = _client()
    pa = actions.plan_update_machine(c, MID, calibrator="JQA")
    assert pa.planner == "plan_update_machine" and "plan_update_machine" in actions.PLANNERS
    fresh = actions.replan(c, pa)
    assert actions.fingerprint(fresh) == actions.fingerprint(pa)


def test_update_verify_reads_back():
    c = _client()
    pa = actions.plan_update_machine(c, MID, calibrator="JQA")
    assert pa.verify(c)["ok"] is False              # fake client does not apply writes
    c.tables["MSM_MACHINE_GET_001"][0]["calibrator"] = "JQA"
    assert pa.verify(c)["ok"] is True


from domain.msm import streaming, tools
from domain.msm.tools import registry
from domain.msm import toolbox


def test_update_tool_registered():
    assert "propose_update_machine" in tools.WRITE_TOOLS
    assert registry.ORDER.index("propose_update_machine") == registry.ORDER.index("propose_archive") + 1
    assert streaming.STEP_LABELS["propose_update_machine"] == "Đang soạn sửa thông tin máy"
    assert "propose_update_machine" in toolbox.MACHINE_ARG_TOOLS
    assert "propose_update_machine" in toolbox.WRITE_MACHINE_TOOLS


def test_update_requires_permission():
    c = _client()
    c.tables["MSM_USER_PERMISSION_CHECK_001"] = [{"userName": "admin", "hasPermission": "N"}]
    c.username = "viewer"
    out = Toolbox(c, kb=object()).call("propose_update_machine", {"machine_id": MID, "pic": "admin"})
    assert out["error"] == "FORBIDDEN" and c.writes == []


def test_update_tool_returns_pending_preview():
    c = _client()
    tb = Toolbox(c, kb=object())
    out = tb.call("propose_update_machine", {"machine_id": MID, "calibrator": "tôi"})
    assert out["kind"] == "update_machine" and out["action_id"] in tb.pending and c.writes == []


def test_update_tool_goes_through_resolution():
    c = _client()
    tb = Toolbox(c, kb=object())
    out = tb.call("propose_update_machine", {"machine_id": MID.lower(), "pic": "admin"})
    assert out["error"] == "NOT_FOUND" and out["clarify"]["options"] == [MID] and tb.pending == {}


# ------------------------------------------------------------------ ISSUE-019 / Feedback #9 tests
def test_update_machine_name():
    c = _client()
    pa = actions.plan_update_machine(c, MID, machine_name="TienTestAgent1234")
    body = pa.steps[0].payload
    assert body["machineName"] == "TienTestAgent1234"
    assert "tên máy" in pa.summary and "TienTestAgent1234" in pa.summary
    assert body["pic"] == "hainv" and body["departmentId"] == "PD"
    assert set(body) == set(actions.UPDATE_KEYS) and len(actions.UPDATE_KEYS) == 25


def test_update_machine_empty_name_validation():
    c = _client()
    with pytest.raises(ValidationError, match="Tên thiết bị không được để trống") as e:
        actions.plan_update_machine(c, MID, machine_name="   ")
    assert e.value.field == "machine_name"


def test_update_spec_hardware_fields():
    c = _client()
    pa = actions.plan_update_machine(
        c, MID,
        model="MD-2026",
        serial_number="SN-9999",
        maker="Mitutoyo",
        spec="0-50mm",
        precision="0.001mm",
        applied_standard="ISO 9001",
        note="Ghi chú mới",
        purpose="Kiểm tra hàng xuất",
        project_name="Project-Alpha",
    )
    body = pa.steps[0].payload
    assert body["model"] == "MD-2026"
    assert body["serialNumber"] == "SN-9999"
    assert body["maker"] == "Mitutoyo"
    assert body["spec"] == "0-50mm"
    assert body["precision"] == "0.001mm"
    assert body["appliedStandard"] == "ISO 9001"
    assert body["note"] == "Ghi chú mới"
    assert body["purpose"] == "Kiểm tra hàng xuất"
    assert body["projectName"] == "Project-Alpha"
    # Verify unedited fields remain intact
    assert body["pic"] == "hainv"
    assert body["lastCalibration"] == 1762300800
    assert body["nextCalibration"] == 1764547200


def test_update_department_valid_and_invalid():
    c = _client()
    # conftest tables has departmentId "PD", update to "MSAP"
    pa = actions.plan_update_machine(c, MID, department_id="MSAP")
    assert pa.steps[0].payload["departmentId"] == "MSAP"
    assert "bộ phận PD → MSAP" in pa.summary

    with pytest.raises(ValidationError, match="Bộ phận") as e:
        actions.plan_update_machine(c, MID, department_id="phòng ban không tồn tại xyz")
    assert e.value.field == "department_id"


def test_update_inspect_cycle():
    c = _client()
    pa = actions.plan_update_machine(c, MID, inspect_cycle=12)
    assert pa.steps[0].payload["inspectCycle"] == 12
    assert "chu kỳ kiểm tra" in pa.summary

    with pytest.raises(ValidationError, match="Chu kỳ kiểm tra phải lớn hơn 0") as e:
        actions.plan_update_machine(c, MID, inspect_cycle=0)
    assert e.value.field == "inspect_cycle"

    with pytest.raises(ValidationError, match="Chu kỳ kiểm tra phải lớn hơn 0") as e:
        actions.plan_update_machine(c, MID, inspect_cycle=-5)
    assert e.value.field == "inspect_cycle"


def test_update_tool_accepts_machine_name():
    c = _client()
    tb = Toolbox(c, kb=object())
    out = tb.call("propose_update_machine", {"machine_id": MID, "machine_name": "TienTestAgent1234"})
    assert out.get("error") is None
    assert out["kind"] == "update_machine"
    assert "TienTestAgent1234" in out["summary"]
    pa = tb.pending[out["action_id"]]
    assert pa.steps[0].payload["machineName"] == "TienTestAgent1234"


def test_update_forbidden_keys_rejected():
    c = _client()
    # Direct call to planner with status or forbidden field raises TypeError
    with pytest.raises(TypeError):
        actions.plan_update_machine(c, MID, status="Broken")  # type: ignore[call-arg]

    # Tool call through Toolbox with status raises BAD_ARGS
    tb = Toolbox(c, kb=object())
    out = tb.call("propose_update_machine", {"machine_id": MID, "status": "Broken"})
    assert out["error"] == "BAD_ARGS"


def test_update_verify_multi_field():
    c = _client()
    pa = actions.plan_update_machine(
        c, MID,
        machine_name="NewName",
        inspect_cycle=6,
        model="NewModel",
    )
    assert pa.verify(c)["ok"] is False
    c.tables["MSM_MACHINE_GET_001"][0]["machineName"] = "NewName"
    c.tables["MSM_MACHINE_GET_001"][0]["inspectCycle"] = 6
    c.tables["MSM_MACHINE_GET_001"][0]["model"] = "NewModel"
    assert pa.verify(c)["ok"] is True


def test_update_replan_multi_field_fingerprint():
    c = _client()
    pa = actions.plan_update_machine(
        c, MID,
        machine_name="NewName",
        department_id="MSAP",
        inspect_cycle=24,
    )
    fresh = actions.replan(c, pa)
    assert actions.fingerprint(fresh) == actions.fingerprint(pa)


def test_update_forbidden_keys_partition():
    writable = {db_k for db_k, _ in actions.UPDATE_TEXT_FIELDS.values()} | {"pic", "calibrator", "departmentId", "inspectCycle"}
    forbidden = set(actions.FORBIDDEN_UPDATE_KEYS)
    assert forbidden.isdisjoint(writable)
    assert forbidden | writable == set(actions.UPDATE_KEYS)
    assert len(forbidden) == 11
    assert len(actions.UPDATE_KEYS) == 25


def test_update_body_preserves_all_forbidden_keys():
    forbidden_values = {
        "id": "999",
        "machineId": MID,
        "status": "Broken",
        "calibrationStatus": "Waiting",
        "lastCalibration": 1762300800,
        "nextCalibration": 1764547200,
        "isMsa": "Y",
        "imgUrl": "http://img.test/photo.jpg",
        "machineAttachment": "attachment.pdf",
        "calibrateSheet": "sheet_calib.xlsx",
        "abnormalSheet": "sheet_abnormal.xlsx",
    }
    c = _client(**forbidden_values)
    pa = actions.plan_update_machine(
        c, MID,
        machine_name="SafeName",
        model="SafeModel",
        inspect_cycle=12,
    )
    body = pa.steps[0].payload
    for k, expected_v in forbidden_values.items():
        assert body[k] == expected_v, f"Forbidden key {k} was altered: {body[k]} != {expected_v}"


def test_update_inspect_cycle_string_and_invalid():
    c = _client()
    pa_str = actions.plan_update_machine(c, MID, inspect_cycle="12")
    assert pa_str.steps[0].payload["inspectCycle"] == 12

    with pytest.raises(ValidationError) as exc_nan:
        actions.plan_update_machine(c, MID, inspect_cycle="abc")
    assert exc_nan.value.field == "inspect_cycle"

    with pytest.raises(ValidationError) as exc_zero:
        actions.plan_update_machine(c, MID, inspect_cycle="0")
    assert exc_zero.value.field == "inspect_cycle"


def test_update_department_case_fold_and_name():
    c = _client()
    pa = actions.plan_update_machine(c, MID, department_id="Laser Drilling")
    assert pa.steps[0].payload["departmentId"] == "LASER DRILLING"

    pa_lower = actions.plan_update_machine(c, MID, department_id="laser drilling")
    assert pa_lower.steps[0].payload["departmentId"] == "LASER DRILLING"


def test_update_replan_fingerprint_differs_on_row_mutation():
    c = _client()
    pa = actions.plan_update_machine(
        c, MID,
        machine_name="NewName",
        department_id="MSAP",
        inspect_cycle=24,
    )
    # Mutate a non-volatile field in the row
    c.tables["MSM_MACHINE_GET_001"][0]["maker"] = "MutatedMaker"
    fresh = actions.replan(c, pa)
    assert actions.fingerprint(fresh) != actions.fingerprint(pa)



