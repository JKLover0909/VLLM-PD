import threading

import pytest

from conftest import MID, _tables
from fakes import BlockingFakeLLM, FakeClient, FakeLLM
from domain.msm import actions
from domain.msm import forms
from domain.msm.service import AgentService, ThreadBusy

TID = "admin:f"
CHANGE = {"machine_id": MID, "status": "Scrap"}


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    from domain.msm import config
    from domain.msm import toolbox
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(toolbox, "audit", lambda *a, **k: None)


@pytest.fixture
def svc(tmp_path):
    return AgentService(engine="graph", db_path=tmp_path / "t.sqlite", kb=object(),
                        llm_factory=lambda: FakeLLM([{"content": "Đã xong.", "tool_calls": []}] * 4))


@pytest.fixture
def cl():
    t = _tables()
    t["MSM_MACHINE_GET_001"][0]["appliedStandard"] = "JIS B 7507"
    return FakeClient(t, username="admin")


def test_propose_persists_pending_and_confirm_works(svc, cl, clock):
    res = svc.propose(cl, TID, "change_status", CHANGE)
    aid = res["pending"]["action_id"]
    assert [p["action_id"] for p in svc.pending(TID)] == [aid]
    out = svc.confirm(cl, TID, aid)
    assert all(st["ok"] for st in out["result"]["steps"])
    assert [w[0] for w in cl.writes] == ["MSM_MACHINE_UPDATE_STATUS_001", "MSM_MACHINE_CALIB_JUDGE_DELETE_001"]


def test_form_never_writes(svc, cl, clock):
    svc.propose(cl, TID, "change_status", CHANGE)
    assert cl.writes == []


def test_validation_errors_by_field(svc, cl, clock):
    res = svc.propose(cl, TID, "judge", {"machine_id": MID, "effective": "N"})
    assert "reschedule_date" in res["errors"]
    assert svc.pending(TID) == []


def test_double_submit_one_card(svc, cl, clock):
    a = svc.propose(cl, TID, "change_status", CHANGE)["pending"]["action_id"]
    b = svc.propose(cl, TID, "change_status", CHANGE)["pending"]["action_id"]
    assert a != b and [p["action_id"] for p in svc.pending(TID)] == [b]

def test_deduplicating_pending_card_logs_superseded_event(svc, cl, clock, monkeypatch):
    from domain.msm import service
    events = []
    monkeypatch.setattr(service, "log", lambda event, **fields: events.append((event, fields)))
    old = svc.propose(cl, TID, "change_status", CHANGE)["pending"]["action_id"]
    new = svc.propose(cl, TID, "change_status", CHANGE)["pending"]["action_id"]
    assert ("action.superseded", {"old": old, "new": new}) in events


def test_propose_rejects_foreign_thread(svc, cl, clock):
    with pytest.raises(KeyError):
        svc.propose(cl, "someone:f", "change_status", CHANGE)


def test_propose_rejects_empty_username(svc, cl, clock):
    cl.username = ""
    with pytest.raises(KeyError):
        svc.propose(cl, ":f", "change_status", CHANGE)
    with pytest.raises(KeyError):
        svc.revise(cl, ":f", "missing", {})
    with pytest.raises(KeyError):
        svc.lookup(cl, ":f", "users", "")


def test_propose_invalid_int_returns_field_error(svc, cl, clock):
    values = {"machine_id": MID, "machine_name": "M", "model": "M", "serial_number": "S",
              "pic": "u", "project_name": "P", "department_id": "D", "spec": "S",
              "precision": "P", "maker": "M", "applied_standard": "A", "inspect_cycle": "abc"}
    result = svc.propose(cl, TID, "create_machine", values)
    assert "inspect_cycle" in result["errors"]


def test_status_change_and_activate_deduplicate(svc, cl, clock):
    svc.propose(cl, TID, "change_status", {"machine_id": MID, "status": "Scrap"})
    cl.tables["MSM_MACHINE_GET_001"][0]["status"] = "Broken"
    cl.tables["MSM_MACHINE_GET_001"][0]["nextCalibration"] = None
    result = svc.propose(cl, TID, "change_status", {"machine_id": MID, "status": "Active",
                                                       "need_calibration": "N"})
    assert len(svc.pending(TID)) == 1
    assert svc.pending(TID)[0]["action_id"] == result["pending"]["action_id"]


def test_revising_unattached_card_keeps_new_note_suffix(svc, cl, clock, monkeypatch):
    from domain.msm import actions

    old_id = svc.propose(cl, TID, "change_status", CHANGE)["pending"]["action_id"]
    monkeypatch.setattr(actions, "replan", lambda *args: pytest.fail("unexpected replan"))
    result = svc.revise(cl, TID, old_id, {"status": "Broken"})
    assert result["pending"]["summary"].find("Broken") >= 0


def test_revise_creates_new_id_and_drops_old(svc, cl, clock):
    old = svc.propose(cl, TID, "change_status", CHANGE)["pending"]["action_id"]
    res = svc.revise(cl, TID, old, {"status": "Broken"})
    new = res["pending"]["action_id"]
    assert new != old and [p["action_id"] for p in svc.pending(TID)] == [new]
    assert "Broken" in res["pending"]["summary"]


def test_revise_keeps_old_card_when_new_invalid(svc, cl, clock):
    old = svc.propose(cl, TID, "change_status", CHANGE)["pending"]["action_id"]
    res = svc.revise(cl, TID, old, {"status": "Lost"})
    assert "status" in res["errors"]
    assert [p["action_id"] for p in svc.pending(TID)] == [old]


def test_revise_ignores_client_kind(svc, cl, clock):
    old = svc.propose(cl, TID, "change_status", CHANGE)["pending"]["action_id"]
    res = svc.revise(cl, TID, old, {"status": "Unused", "kind": "judge", "machine_id": "OTHER"})
    assert res["pending"]["kind"] == "change_status" and res["pending"]["machineId"] == MID

def test_revise_create_machine_uses_new_machine_id(svc, cl, clock):
    old = svc.propose(cl, TID, "create_machine", {
        "machine_id": "NEW-CREATE", "machine_name": "M", "model": "M", "serial_number": "S",
        "pic": "u", "project_name": "P", "department_id": "D", "spec": "S",
        "precision": "P", "maker": "M", "applied_standard": "A", "need_calibration": "N"
    })["pending"]["action_id"]
    res = svc.revise(cl, TID, old, {
        "machine_id": "NEW-ID", "machine_name": "M", "model": "M", "serial_number": "S",
        "pic": "u", "project_name": "P", "department_id": "D", "spec": "S",
        "precision": "P", "maker": "M", "applied_standard": "A", "need_calibration": "N"
    })
    assert res["pending"]["machineId"] == "NEW-ID"


def test_revise_keeps_attachment_url(svc, cl, clock):
    tb, _ = svc._slot(TID, cl)
    pa = actions.plan_record_calibration(cl, MID, "VMI", "2026-11-15", calib_attachment="/api/f/1")
    tb.pending[pa.id] = pa
    from domain.msm.graph.state import dump_tb
    svc._graph.update_state(svc._cfg(TID), dump_tb(tb), as_node="answer")
    res = svc.revise(cl, TID, pa.id, {"calibration_unit": "QUATEST 3", "calibration_date": "2026-11-15"})
    new = res["pending"]["action_id"]
    tb2, _ = svc._slot(TID, cl)
    from domain.msm.graph.state import load_tb
    load_tb(tb2, svc._graph.get_state(svc._cfg(TID)).values)
    assert tb2.pending[new].params["calib_attachment"] == "/api/f/1"
    assert res["pending"]["params"]["has_attachment"] is True


def test_revise_not_self_locked(svc, cl, clock):
    old = svc.propose(cl, TID, "change_status", CHANGE)["pending"]["action_id"]
    assert "pending" in svc.revise(cl, TID, old, {"status": "Broken"})


def test_propose_busy_while_ask_runs(tmp_path, cl, clock):
    started, release = threading.Event(), threading.Event()
    svc = AgentService(engine="graph", db_path=tmp_path / "b.sqlite", kb=object(),
                       llm_factory=lambda: BlockingFakeLLM([{"content": "x", "tool_calls": []}], started, release))
    t = threading.Thread(target=lambda: svc.ask(cl, TID, "xin chào"))
    t.start()
    assert started.wait(5)
    with pytest.raises(ThreadBusy):
        svc.propose(cl, TID, "change_status", CHANGE)
    release.set()
    t.join(5)


def test_lookup_departments_and_users(svc, clock):
    t = _tables()
    t["MSM_MACHINE_GET_001"][0]["departmentId"] = "LASER DRILLING,PLATING"
    t["SLM_USER_GET_001"] = [{"userName": "hainv", "fullName": "Nguyễn Văn Hải"}]
    c = FakeClient(t, username="admin")
    assert {d["value"] for d in svc.lookup(c, TID, "departments", "laser")} == {"LASER DRILLING"}
    assert svc.lookup(c, TID, "users", "hải")[0]["value"] == "hainv"
