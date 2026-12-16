import pytest

from conftest import MID
from domain.msm import actions, rules as domain
from domain.msm.agent import Agent
from domain.msm.client import MsmApiError, MsmAuthError
from domain.msm import toolbox

MID2 = "AGENT-T02"
NEW = "AGENT-T03"
CAL = "2026-11-15"


def _new_machine_args():
    return {"machineId": NEW, "machineName": "Máy mới", "model": "M", "serialNumber": "S",
            "pic": "a", "projectName": "P", "departmentId": "D", "spec": "Sp",
            "precision": "1", "maker": "Maker", "appliedStandard": "ISO",
            "needCalibration": "Y", "nextCalibration": "2027-01-01", "inspectCycle": 6}


def _new_machine_tool_args():
    return {"machine_id": NEW, "machine_name": "Máy mới", "model": "M", "serial_number": "S",
            "pic": "a", "project_name": "P", "department_id": "D", "spec": "Sp",
            "precision": "1", "maker": "Maker", "applied_standard": "ISO",
            "need_calibration": "Y", "next_calibration": "2027-01-01", "inspect_cycle": 6}


@pytest.fixture(autouse=True)
def audit_spy(monkeypatch):
    calls = []
    monkeypatch.setattr(toolbox, "audit", lambda user, pa, res: calls.append((user, pa, res)))
    return calls


def test_every_planner_sets_planner_and_params(tb):
    cases = [
        ("plan_create_machine", lambda: actions.plan_create_machine(tb.c, _new_machine_args())),
        ("plan_record_calibration",
         lambda: actions.plan_record_calibration(tb.c, MID, "VMI", CAL, "2027-05-15")),
        ("plan_judge", lambda: actions.plan_judge(tb.c, MID, "y")),
        ("plan_change_status", lambda: actions.plan_change_status(tb.c, MID, "Scrap")),
        ("plan_archive", lambda: actions.plan_archive(tb.c, MID, True)),
        ("plan_activate", lambda: actions.plan_activate(tb.c, MID2, "N")),
        ("plan_msa_period",
         lambda: actions.plan_msa_period(tb.c, MID, "2026", "1", plan_date="2026-03-01")),
    ]
    for name, make in cases:
        pa = make()
        assert pa.planner == name
        assert pa.planner in actions.PLANNERS
        fresh = actions.replan(tb.c, pa)
        assert (fresh.id, fresh.created) == (pa.id, pa.created)
        assert (fresh.planner, fresh.params) == (pa.planner, pa.params)
        assert actions.fingerprint(fresh) == actions.fingerprint(pa)

    t = dict(tb.c.tables)
    t["MSM_MACHINE_GET_001"] = [dict(r, id=str(i)) for i, r in enumerate(t["MSM_MACHINE_GET_001"], 1)]
    from fakes import FakeClient
    c2 = FakeClient(t)
    pa = actions.plan_update_machine(c2, MID, calibrator="JQA")
    assert pa.planner == "plan_update_machine" and actions.fingerprint(actions.replan(c2, pa)) == actions.fingerprint(pa)

    assert actions.plan_judge(tb.c, MID, "y").params["effective"] == "y"
    msa = actions.plan_msa_period(tb.c, MID, "2026", "1", plan_date="2026-03-01")
    assert msa.params["year"] == "2026" and msa.params["period"] == "1"


def test_fingerprint_ignores_plan_time(tb, clock):
    pa = actions.plan_create_machine(tb.c, _new_machine_args())
    fp = actions.fingerprint(pa)
    before = pa.steps[0].payload["registeredDate"]
    clock(hours=1)
    fresh = actions.replan(tb.c, pa)
    assert fresh.steps[0].payload["registeredDate"] != before
    assert actions.fingerprint(fresh) == fp


def test_replan_keeps_attachment_urls(tb):
    tb.add_upload("cert.pdf", "u1")
    card = tb.call("propose_record_calibration",
                   {"machine_id": MID, "calibration_unit": "VMI", "calibration_date": CAL})
    assert tb.uploads == []
    res = tb.confirm(card["action_id"])
    assert res["ok"] is True
    calib = next(p for api, verb, p in tb.c.writes if api == "MSM_MACHINE_CALIB_JUDGE_UPDATE_001")
    assert calib["calibAttachment"] == "u1"


def test_confirm_executes_fresh_steps(tb, audit_spy):
    tb.add_upload("cert.pdf", "u1")
    card = tb.call("propose_record_calibration",
                   {"machine_id": MID, "calibration_unit": "VMI", "calibration_date": CAL})
    pa = tb.pending[card["action_id"]]
    expected = [s.api for s in pa.steps]
    res = tb.confirm(card["action_id"])
    assert res["ok"] is True
    assert [api for api, verb, p in tb.c.writes] == expected
    assert "Đính kèm" in card["summary"]
    assert audit_spy[-1][1].summary == card["summary"]


def test_confirm_stale_when_machine_deleted(tb, audit_spy):
    card = tb.call("propose_change_status", {"machine_id": MID, "status": "Scrap"})
    tb.c.tables["MSM_MACHINE_GET_001"] = [
        r for r in tb.c.tables["MSM_MACHINE_GET_001"] if r["machineId"] != MID]
    res = tb.confirm(card["action_id"])
    assert res["error"] == "STALE"
    assert tb.c.writes == []
    assert audit_spy[-1][2] == {"ok": False, "steps": []}


def test_confirm_blocks_when_replan_invalid(tb):
    card = tb.call("propose_create_machine", _new_machine_tool_args())
    tb.c.tables["MSM_MACHINE_GET_ALL_MACHINE_ID_001"].append({"machineId": NEW})
    res = tb.confirm(card["action_id"])
    assert res["error"] == "STALE"
    assert tb.c.writes == []


def test_changed_returns_new_pending(tb):
    card = tb.call("propose_judge", {"machine_id": MID, "effective": "Y"})
    old_id = card["action_id"]
    old_summary = card["summary"]
    tb.c.tables["MSM_MACHINE_GET_001"][0]["nextDueDate"] = domain.parse_date("2027-06-15")
    res = tb.confirm(old_id)
    assert res["error"] == "CHANGED"
    new_id = res["pending"]["action_id"]
    assert new_id != old_id
    assert new_id in tb.pending
    assert tb.c.writes == []
    assert "2027-06-15" in res["pending"]["summary"]
    assert "2027-05-15" in old_summary


def test_changed_card_keeps_notes(tb):
    tb.add_upload("cert.pdf", "u1")
    card = tb.call("propose_record_calibration",
                   {"machine_id": MID, "calibration_unit": "VMI", "calibration_date": CAL})
    assert "Đính kèm" in card["summary"]
    tb.c.tables["MSM_MACHINE_GET_001"][0]["nextCalibration"] = domain.parse_date("2026-12-15")
    res = tb.confirm(card["action_id"])
    assert res["error"] == "CHANGED"
    assert "Đính kèm" in res["pending"]["summary"]
    new_id = res["pending"]["action_id"]
    done = tb.confirm(new_id)
    assert done["ok"] is True
    calib = next(p for api, verb, p in tb.c.writes if api == "MSM_MACHINE_CALIB_JUDGE_UPDATE_001")
    assert calib["calibAttachment"] == "u1"


def test_api_error_during_replan_keeps_pending(tb, monkeypatch):
    card = tb.call("propose_change_status", {"machine_id": MID, "status": "Scrap"})

    def boom(*args, **kwargs):
        raise MsmApiError("mất kết nối MSM")

    monkeypatch.setattr(tb.c, "rows", boom)
    res = tb.confirm(card["action_id"])
    assert res["error"] == "API"
    assert res["retry"] is True
    assert card["action_id"] in tb.pending
    assert tb.c.writes == []


def test_auth_error_during_replan_reraises(tb, monkeypatch):
    card = tb.call("propose_change_status", {"machine_id": MID, "status": "Scrap"})

    def boom(*args, **kwargs):
        raise MsmAuthError("JWT hết hạn")

    monkeypatch.setattr(tb.c, "rows", boom)
    with pytest.raises(MsmAuthError):
        tb.confirm(card["action_id"])
    assert card["action_id"] in tb.pending


class _NoLLM:
    def chat(self, *args, **kwargs):
        raise AssertionError("LLM không được gọi khi thao tác CHANGED")


def test_agent_confirm_changed_does_not_call_llm(tb):
    card = tb.call("propose_judge", {"machine_id": MID, "effective": "Y"})
    tb.c.tables["MSM_MACHINE_GET_001"][0]["nextDueDate"] = domain.parse_date("2027-06-15")
    agent = Agent(tb, llm=_NoLLM())
    out = agent.confirm(card["action_id"])
    new_id = out["result"]["pending"]["action_id"]
    assert out["answer"].startswith("Dữ liệu đã thay đổi")
    assert out["pending_ids"] == [new_id]
    assert "chưa thực thi" in agent.history[-1]["content"]
