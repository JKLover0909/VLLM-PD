from domain.msm import rules as domain
from domain.msm.tools import Toolbox
from fakes import FakeClient


def test_due_within_days_excludes_overdue_and_no_calibration(clock):
    rows = [
        {"machineId": "overdue", "status": "Active", "needCalibration": "Y",
         "nextCalibration": domain.parse_date("2026-10-30"), "calibrationStatus": "Not due yet"},
        {"machineId": "today", "status": "Active", "needCalibration": "Y",
         "nextCalibration": domain.parse_date("2026-11-04"), "calibrationStatus": "Not due yet"},
        {"machineId": "soon", "status": "Active", "needCalibration": "Y",
         "nextCalibration": domain.parse_date("2026-11-14"), "calibrationStatus": "Not due yet"},
        {"machineId": "later", "status": "Active", "needCalibration": "Y",
         "nextCalibration": domain.parse_date("2026-12-14"), "calibrationStatus": "Not due yet"},
        {"machineId": "none", "status": "Active", "needCalibration": "N",
         "nextCalibration": domain.parse_date("2026-11-14"), "calibrationStatus": "No need calibration"},
    ]
    tb = Toolbox(FakeClient({"MSM_MACHINE_GET_001": rows}), kb=object())
    out = tb.call("search_machines", {"due_within_days": 30})
    assert [m["machineId"] for m in out["machines"]] == ["today", "soon"]
