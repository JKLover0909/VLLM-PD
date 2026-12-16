from conftest import MID
from domain.msm.tools.write import prepare_form


def test_prepare_form_merges_initial_values(tb):
    out = prepare_form(tb, "create_machine", initial={"machine_name": "Thước cặp", "department_id": "PD"})
    form_initial = out["form"]["initial"]
    assert form_initial["machine_name"] == "Thước cặp"
    assert form_initial["department_id"] == "PD"


def test_prepare_form_update_machine(tb):
    out = prepare_form(tb, "update_machine", machine_id=MID)
    assert "form" in out
    assert out["form"]["kind"] == "update_machine"
    assert out["form"]["initial"]["machine_id"] == MID
    assert out["form"]["initial"]["machine_name"] == "Máy thử"


def test_prepare_form_update_machine_unknown(tb):
    out = prepare_form(tb, "update_machine", machine_id="UNKNOWN_XYZ")
    assert "form" in out
    assert out["form"]["initial"]["machine_id"] == "UNKNOWN_XYZ"


def test_prepare_form_record_calibration_prefills_date_and_standard(tb):
    out = prepare_form(tb, "record_calibration", machine_id=MID)
    initial = out["form"]["initial"]
    assert "calibration_date" in initial
    assert "applied_standard" in initial
    assert initial["applied_standard"] == "JIS B 7507"


def test_prepare_form_initial_overrides_db_prefill(tb):
    # User-supplied initial values must win over DB prefill (EGM R4)
    out = prepare_form(tb, "update_machine", machine_id=MID, initial={"machine_name": "Tên Người Dùng Sửa"})
    assert out["form"]["initial"]["machine_name"] == "Tên Người Dùng Sửa"
    assert out["form"]["initial"]["machine_id"] == MID
