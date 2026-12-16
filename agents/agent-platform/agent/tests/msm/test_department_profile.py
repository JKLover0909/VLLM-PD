"""B6: get_department_profile tool tests."""
from conftest import MID, MID2, _machine, _tables
from domain.msm.tools import Toolbox, WRITE_TOOLS
from fakes import FakeClient


def _dept_tb():
    tables = _tables()
    tables["MSM_MACHINE_GET_001"] = [
        _machine(departmentId="PD"),
        _machine(machineId=MID2, status="Broken", departmentId="AOI", nextCalibration=None, nextDueDate=None),
    ]
    tables["SYS_GROUP_GET_001"] = [
        {"groupId": "PD", "groupName": "Production"},
        {"groupId": "AOI", "groupName": "AOI"},
    ]
    return Toolbox(FakeClient(tables), kb=object())


def test_department_profile_counts_and_msa():
    out = _dept_tb().call("get_department_profile", {"department": "PD", "year": 2026})
    assert out["found"] is True
    assert out["department"] == "PD"
    assert out["total_machines"] == 1
    assert isinstance(out["status_counts"], dict)
    assert isinstance(out["overdue_machines"], list)
    assert isinstance(out["stuck_items"], list)
    assert out["msa_summary"]["year"] == 2026
    assert out["msa_summary"]["total"] == 1
    assert "get_department_profile" not in WRITE_TOOLS


def test_department_profile_unknown_suggests():
    out = _dept_tb().call("get_department_profile", {"department": "UNKNOWN_XYZZZ"})
    assert out["found"] is False
    assert "suggestions" in out
