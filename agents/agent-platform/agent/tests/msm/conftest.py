import os
os.environ["EMBEDDING_ENABLED"] = "false"   # unit tests never call an embedding server
os.environ["MSM_VIEW_API_KEY"] = ""         # unit tests stay on the Oracle path (design 2026-11-25)
import tempfile
os.environ["AGENT_DATA_DIR"] = tempfile.mkdtemp(prefix="msm-test-data-")
os.environ["AGENT_LOG_DIR"] = tempfile.mkdtemp(prefix="msm-test-logs-")
import datetime as dt
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # agent/ → import domain.msm

from fakes import FakeClient
from domain.msm import rules as domain
from domain.msm.tools import Toolbox

MID = "AGENT-T01"
MID2 = "AGENT-T02"
NOW = dt.datetime(2026, 11, 4, 9, 0, tzinfo=domain.TZ)
DUE = domain.parse_date("2026-12-01")
NEXT_DUE = domain.parse_date("2027-05-15")
CAL = "2026-11-15"


def _machine(**over):
    m = {"machineId": MID, "machineName": "Máy thử", "status": "Active",
         "calibrationStatus": "In progress", "nextCalibration": DUE, "nextDueDate": NEXT_DUE,
          "inspectCycle": 6, "appliedStandard": "JIS B 7507", "abnormalSheet": "N", "calibrateSheet": "N",
         "model": "X", "serialNumber": "S"}
    m.update(over)
    return m


def _tables():
    return {
        "MSM_MACHINE_GET_001": [_machine(), _machine(machineId=MID2, status="Broken",
                                                     nextCalibration=None, nextDueDate=None)],
        "MSM_MACHINE_ARCHIVE_GET_001": [_machine(isArchive="Y")],
        "MSM_MACHINE_GET_ALL_MACHINE_ID_001": [{"machineId": MID}, {"machineId": MID2}],
        "MSM_MACHINE_CALIB_JUDGE_GET_001": [{
            "machineId": MID, "calibrationUnit": "VMI", "calibrationDate": domain.parse_date(CAL),
            "managerId": "admin", "calibAttachment": "", "calibRecordSheet": "", "noteCalib": "",
            "nextCalibrationHistory": DUE,
        }],
        "MSA_JUDGE_GET_001": [{
            "machineId": MID, "year": 2026, "planDateUnix": "", "resultDateUnix": "",
            "prdSample": "5", "dataType": "var", "object": "dim", "conclusion": "",
            "isJudgeOk": "", "gageRrAttachment": "",
        }],
        "MSA_MACHINE_GET_CURRENT_PERIODIC_001": [{"machineId": MID, "year": 2026, "periodic": 12}],
        "MSM_USER_PERMISSION_CHECK_001": [{"userName": "admin", "hasPermission": "Y"}],
        "SLM_USER_GET_001": [
            {"userName": "admin", "fullName": "Admin"},
            {"userName": "hainv", "fullName": "Nguyễn Văn Hải"},
            {"userName": "a", "fullName": "User A"},
            {"userName": "u", "fullName": "User U"},
        ],
        "MSM_PROCESS_PHYSICAL_GET": [
            {"processId": "LASER DRILLING", "processName": "LASER DRILLING"},
            {"processId": "MSAP", "processName": "MSAP"},
            {"processId": "PD", "processName": "PD"},
            {"processId": "D", "processName": "D"},
        ],
        "MSM_MACHINE_DEPARTMENT_GET": [
            {"departmentId": "PD", "departmentName": "PD"},
            {"departmentId": "MSAP", "departmentName": "MSAP"},
            {"departmentId": "LASER DRILLING", "departmentName": "LASER DRILLING"},
            {"departmentId": "D", "departmentName": "D"},
        ],
    }


@pytest.fixture
def clock(monkeypatch):
    state = {"now": NOW}
    monkeypatch.setattr(domain, "now", lambda: state["now"])

    def advance(**kw):
        state["now"] += dt.timedelta(**kw)
        return state["now"]

    return advance


@pytest.fixture
def client():
    return FakeClient(_tables(), username="admin")


@pytest.fixture
def fake_client(client):
    return client


@pytest.fixture
def tb(client, clock):
    return Toolbox(client, kb=object())
