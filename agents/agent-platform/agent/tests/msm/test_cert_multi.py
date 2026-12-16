from conftest import MID
from domain.msm.tools import write


def _cert(serial, unit="VMI"):
    return {"machine_id": MID, "serial": serial, "calibration_unit": unit,
            "calibration_date": "2026-11-15", "result": "PASS"}


def _upload(tb, name, fields):
    tb.add_upload(name, f"https://files.test/{name}", b"x", "image/png")
    tb.uploads[-1]["fields"] = fields


def test_cert_multi_asks_choice(tb):
    tb.llm = object()
    _upload(tb, "a.png", _cert("S-OTHER"))
    _upload(tb, "b.png", _cert("S-OTHER2"))
    out = write.propose_calibration_from_certificate(tb, MID)
    assert out["error"] == "VALIDATION"
    assert "a.png" in out["message"] and "b.png" in out["message"]
    assert tb.pending == {}


def test_cert_serial_wins(tb):
    tb.llm = object()
    _upload(tb, "wrong.png", _cert("S-OTHER", unit="Khác"))
    _upload(tb, "right.png", _cert("S"))
    out = write.propose_calibration_from_certificate(tb, MID)
    assert out.get("action_id")
    assert tb.pending[out["action_id"]].params["calibration_unit"] == "VMI"
    assert tb.pending[out["action_id"]].params["calib_attachment"] == "https://files.test/right.png"
    assert [u["name"] for u in tb.uploads] == ["wrong.png"]

def test_forbidden_certificate_keeps_all_uploads(tb):
    tb.c.username = "viewer"
    tb.c.tables["MSM_USER_PERMISSION_CHECK_001"] = [{"userName": "viewer", "hasPermission": "N"}]
    tb.llm = object()
    _upload(tb, "wrong.png", _cert("S-OTHER"))
    _upload(tb, "right.png", _cert("S"))
    out = write.propose_calibration_from_certificate(tb, MID)
    assert out["error"] == "FORBIDDEN"
    assert {u["name"] for u in tb.uploads} == {"wrong.png", "right.png"}
