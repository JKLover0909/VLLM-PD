from domain.msm.client import MsmApiError
from domain.msm.tools import registry
from domain.msm.tools.resolution import (near_machine_ids, norm_id,
                                        strip_conversational_fillers)
from domain.msm.toolbox import MACHINE_ARG_TOOLS, WRITE_MACHINE_TOOLS


def test_norm_id():
    assert norm_id("May-11") == "may11"
    assert norm_id("MM-01/A") == "mm01a"
    assert norm_id(" máy 11 ") == "máy11"
    assert norm_id("") == ""
    assert norm_id(None) == ""


def test_near_machine_ids_exact_norm():
    all_ids = ["May11", "May12", "MM-01", "CNC-05"]
    assert near_machine_ids("may-11", all_ids) == ["May11"]
    assert near_machine_ids("mm01", all_ids) == ["MM-01"]


def test_near_machine_ids_prefix_and_typo():
    all_ids = ["May11", "May12", "May21", "MM-01"]
    cands = near_machine_ids("May1", all_ids, limit=3)
    assert "May11" in cands and "May12" in cands
    assert len(cands) <= 3


def test_near_machine_ids_contains():
    all_ids = ["HD-01-05", "MM-01", "May11"]
    assert near_machine_ids("hd", all_ids) == ["HD-01-05"]


def test_near_machine_ids_difflib_typo():
    all_ids = ["May11", "May12", "CNC-05"]
    assert near_machine_ids("May13", all_ids) == ["May11", "May12"]


def test_near_machine_ids_collision_returns_both():
    all_ids = ["HD-01-05", "HD0105", "MM-01"]
    assert set(near_machine_ids("hd0105", all_ids)) == {"HD-01-05", "HD0105"}


def test_near_machine_ids_limit_and_empty_query():
    all_ids = ["May10", "May11", "May12", "May13"]
    assert near_machine_ids("May1", all_ids, limit=2) == ["May10", "May11"]
    assert near_machine_ids("", all_ids) == []
    assert near_machine_ids(None, all_ids) == []


# ---------------- Task 2: Toolbox.call resolution interceptor

def _spy(monkeypatch, name):
    """Ghi lại args nếu tool thật sự được gọi."""
    calls = []
    monkeypatch.setattr(registry.REGISTRY[name], "fn",
                        lambda tb, **args: calls.append(args) or {"spy": True})
    return calls


def test_machine_arg_tools_scope():
    assert MACHINE_ARG_TOOLS == {
        "get_machine_detail",
        "get_msa_plan",
        "propose_calibration_from_certificate",
        "propose_record_calibration",
        "propose_judge",
        "propose_change_status",
        "propose_activate",
        "propose_msa_period",
        "propose_archive",
        "propose_update_machine",
    }
    assert WRITE_MACHINE_TOOLS == MACHINE_ARG_TOOLS - {"get_machine_detail", "get_msa_plan"}
    assert "propose_create_machine" not in MACHINE_ARG_TOOLS
    assert "prepare_form" not in MACHINE_ARG_TOOLS


def test_read_tool_resolves_normalized_id(tb):
    out = tb.call("get_machine_detail", {"machine_id": "agent-t01"})
    assert out["found"] is True
    assert out["machine"]["machineId"] == "AGENT-T01"
    assert out["resolved"] == {"from": "agent-t01", "to": "AGENT-T01"}


def test_read_tool_exact_id_runs_without_resolved(tb):
    out = tb.call("get_machine_detail", {"machine_id": "AGENT-T01"})
    assert out["found"] is True
    assert "resolved" not in out


def test_read_tool_exact_loose_id_runs(tb):
    tb.turn_loose_ids = {"AGENT-T01"}
    out = tb.call("get_machine_detail", {"machine_id": "AGENT-T01"})
    assert out["found"] is True


def test_write_tool_normalized_id_asks_first(tb, monkeypatch):
    calls = _spy(monkeypatch, "propose_archive")
    out = tb.call("propose_archive", {"machine_id": "agent-t01"})
    assert out["error"] == "NOT_FOUND"
    assert out["clarify"] == {"field": "machine_id", "asked": "agent-t01", "options": ["AGENT-T01"]}
    assert "AGENT-T01" in out["next"]
    assert calls == []
    assert tb.pending == {}


def test_write_tool_exact_loose_id_asks_first(tb, monkeypatch):
    calls = _spy(monkeypatch, "propose_archive")
    tb.turn_loose_ids = {"AGENT-T01"}
    out = tb.call("propose_archive", {"machine_id": "AGENT-T01"})
    assert out["error"] == "NOT_FOUND"
    assert out["clarify"] == {"field": "machine_id", "asked": "AGENT-T01", "options": ["AGENT-T01"]}
    assert calls == []
    assert tb.pending == {}


def test_write_tool_exact_id_runs_when_not_loose(tb):
    tb.turn_loose_ids = set()
    out = tb.call("propose_archive", {"machine_id": "AGENT-T01"})
    assert "action_id" in out
    assert len(tb.pending) == 1
    assert "resolved" not in out


def test_unknown_id_returns_candidates_without_running(tb, monkeypatch):
    calls = _spy(monkeypatch, "get_machine_detail")
    out = tb.call("get_machine_detail", {"machine_id": "AGENT-T9"})
    assert out["error"] == "NOT_FOUND"
    assert out["clarify"]["field"] == "machine_id"
    assert out["clarify"]["asked"] == "AGENT-T9"
    assert out["clarify"]["options"]
    assert calls == []
    assert "một câu" in out["next"]


def test_unknown_id_without_candidates_omits_clarify(tb, monkeypatch):
    calls = _spy(monkeypatch, "get_machine_detail")
    out = tb.call("get_machine_detail", {"machine_id": "ZZZZ-99"})
    assert out["error"] == "NOT_FOUND"
    assert "clarify" not in out
    assert "ZZZZ-99" in out["message"]
    assert calls == []


def test_read_tool_msa_plan_resolves_normalized_id(tb):
    out = tb.call("get_msa_plan", {"year": 2026, "machine_id": "agent-t01"})
    assert out["resolved"] == {"from": "agent-t01", "to": "AGENT-T01"}
    assert out["count"] == 1


def test_write_tool_unknown_msa_period_asks_first(tb, monkeypatch):
    calls = _spy(monkeypatch, "propose_msa_period")
    out = tb.call("propose_msa_period", {"machine_id": "AGENT-T9", "year": 2026, "period": 1})
    assert out["error"] == "NOT_FOUND"
    assert out["clarify"]["options"]
    assert calls == []
    assert tb.pending == {}


def test_certificate_unknown_id_asks_first(tb, monkeypatch):
    calls = _spy(monkeypatch, "propose_calibration_from_certificate")
    out = tb.call("propose_calibration_from_certificate", {"machine_id": "AGENT-T9"})
    assert out["error"] == "NOT_FOUND"
    assert out["clarify"]["options"]
    assert calls == []
    assert tb.pending == {}


def test_empty_catalog_runs_tool(tb, monkeypatch):
    monkeypatch.setattr(tb, "machine_ids", lambda: [])
    out = tb.call("get_machine_detail", {"machine_id": "AGENT-T01"})
    assert out["found"] is True


def test_machine_ids_error_falls_through(tb, monkeypatch):
    def boom():
        raise MsmApiError("down")
    monkeypatch.setattr(tb, "machine_ids", boom)
    out = tb.call("get_machine_detail", {"machine_id": "AGENT-T01"})
    assert out["found"] is True


# ---------------- Task 3: conversational fillers + find_person fuzzy match

def test_strip_conversational_fillers():
    assert strip_conversational_fillers("nguyễn thị thanh thôi") == "nguyễn thị thanh"
    assert strip_conversational_fillers("máy May11 nhé") == "máy May11"
    assert strip_conversational_fillers("cho tôi xem máy May11 được không") == "cho tôi xem máy May11"
    assert strip_conversational_fillers("May11 nhé ạ") == "May11"
    assert strip_conversational_fillers("May11") == "May11"
    assert strip_conversational_fillers("") == ""
    assert strip_conversational_fillers(None) == ""


def test_find_person_with_filler_word(tb):
    out = tb.call("find_person", {"query": "nguyễn văn hải thôi"})
    assert out["count"] == 1
    assert out["people"][0]["userName"] == "hainv"


def test_find_person_real_name_ending_thoi_not_mutilated(tb):
    tb.c.tables["SLM_USER_GET_001"] = [
        {"userName": "nguyenvan", "fullName": "Nguyễn Văn"},
        {"userName": "nguyenvanthoi", "fullName": "Nguyễn Văn Thôi"},
    ]
    tb._users = None
    out = tb.call("find_person", {"query": "Nguyễn Văn Thôi"})
    assert out["count"] == 1
    assert out["people"][0]["userName"] == "nguyenvanthoi"


def test_find_person_fuzzy_accent_folding(tb):
    out = tb.call("find_person", {"query": "nguyen van hai"})
    assert out["count"] == 1
    assert out["people"][0]["userName"] == "hainv"


def test_find_person_no_hit_suggests(tb):
    out = tb.call("find_person", {"query": "ngô quang thôi"})
    assert out["count"] == 0
    assert out["suggestions"]


def test_resolve_reloads_ids_for_new_machine(tb):
    tb.machine_ids()                                   # cache filled before the machine exists
    new = dict(tb.c.tables["MSM_MACHINE_GET_001"][0], machineId="NEW-01")
    tb.c.tables["MSM_MACHINE_GET_001"].append(new)
    tb.c.tables["MSM_MACHINE_GET_ALL_MACHINE_ID_001"].append({"machineId": "NEW-01"})
    out = tb.call("get_machine_detail", {"machine_id": "NEW-01"})
    assert out.get("error") != "NOT_FOUND" and "NEW-01" in tb.machine_ids()


def test_resolve_no_reload_when_cached(tb, monkeypatch):
    tb.machine_ids()
    calls = []
    orig = tb.c.rows
    monkeypatch.setattr(tb.c, "rows", lambda api, *a, **k: (calls.append(api), orig(api, *a, **k))[1])
    tb.resolve_machine("get_machine_detail", {"machine_id": tb.machine_ids()[0]})
    assert "MSM_MACHINE_GET_ALL_MACHINE_ID_001" not in calls
