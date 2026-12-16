"""006 S2: context in both engines (design v3)."""
import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from conftest import MID, MID2, _machine, _tables
from fakes import FakeClient, FakeLLM, StubKB
from domain.msm.agent import Agent
from domain.msm.graph.build import build_graph
from domain.msm import guards
from domain.msm.graph.state import Ctx, load_tb
from domain.msm.tools import Toolbox

ENGINES = ["graph", "legacy"]


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    from domain.msm import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)


def answer(text):
    return {"content": text, "tool_calls": []}


def tool(cid, name, **args):
    return {"content": "", "tool_calls": [{"id": cid, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]}


def _tables_with_ids():
    t = _tables()
    t["MSM_MACHINE_GET_001"] = [dict(r, id=str(i)) for i, r in enumerate(t["MSM_MACHINE_GET_001"], 1)]
    t["MSM_MACHINE_CALIB_JUDGE_GET_003"] = [
        {"machineId": MID, "machineName": "Máy thử", "departmentName": "PD", "pic": "admin",
         "nextCalibrationHistory": 1764435600},     # domain.parse_date("2025-11-30")
        {"machineId": MID2, "machineName": "Máy 2", "departmentName": "PD", "pic": "admin",
         "nextCalibrationHistory": 1764435600}]
    return t


class Session:
    """Runs the same turns through one engine, keeping state between turns."""

    def __init__(self, engine, script, hits=None):
        self.engine = engine
        self.client = FakeClient(_tables_with_ids(), username="admin")
        self.tb = Toolbox(self.client, kb=StubKB(hits))
        self.llm = FakeLLM(script)
        if engine == "legacy":
            self.ag = Agent(self.tb, llm=self.llm)
        else:
            self.graph = build_graph(InMemorySaver())
            self.cfg = {"configurable": {"thread_id": "t"}, "recursion_limit": 80}

    def ask(self, text):
        if self.engine == "legacy":
            out = self.ag.ask(text)
            return {"answer": out["answer"], "calls": out["tool_calls"], "pending_ids": out["pending_ids"],
                    "active_set": list(self.ag.active_set), "entities": list(self.ag.entities),
                    "pending_intent": self.ag.pending_intent}
        load_tb(self.tb, self.graph.get_state(self.cfg).values)
        self.tb.llm = self.llm
        st = self.graph.invoke({"input": {"type": "ask", "text": text}}, config=self.cfg,
                               context=Ctx(self.tb, self.llm), durability="exit")
        return {"answer": st["answer"], "calls": st["calls"], "pending_ids": st["pending_ids"],
                "active_set": list(st.get("active_set") or []), "entities": list(st.get("entities") or []),
                "pending_intent": st.get("pending_intent") or ""}


PLAN = [tool("p1", "get_calibration_plan", month="2025-11"), answer("Kế hoạch có 2 máy.")]


@pytest.mark.parametrize("engine", ENGINES)
def test_list_result_hydrates_active_set_both_engines(engine):
    s = Session(engine, PLAN)
    r = s.ask("kế hoạch hiệu chuẩn tháng 11/2025")
    assert r["active_set"] == [MID, MID2] and r["entities"][:2] == [MID, MID2]


@pytest.mark.parametrize("engine", ENGINES)
def test_docs_skipped_on_action_turn_with_targets(engine):
    from test_doc_grounding import hit
    s = Session(engine, PLAN + [tool("w1", "propose_update_machine", machine_id=MID, calibrator="tôi"),
                                tool("w2", "propose_update_machine", machine_id=MID2, calibrator="tôi"),
                                answer("Đã soạn 2 thao tác.")], hits=[hit()])
    s.ask("kế hoạch hiệu chuẩn tháng 11/2025")
    r = s.ask("cả 2 luôn cập nhật người hiệu chuẩn là tôi")
    assert all(c["tool"] != "search_docs" for c in r["calls"])
    assert len(r["pending_ids"]) == 2 and s.client.writes == []


@pytest.mark.parametrize("engine", ENGINES)
def test_docs_kept_on_howto_with_entities(engine):
    from test_doc_grounding import hit
    s = Session(engine, PLAN + [answer("Vào màn hình Hiệu chuẩn.")], hits=[hit()])
    s.ask("kế hoạch hiệu chuẩn tháng 11/2025")
    r = s.ask("cập nhật thông tin hiệu chuẩn như thế nào")
    assert r["calls"][0]["tool"] == "search_docs"


@pytest.mark.parametrize("engine", ENGINES)
def test_two_targets_two_pending_zero_writes(engine):
    s = Session(engine, PLAN + [answer("Bạn muốn vai trò gì?"),
                                tool("w1", "propose_update_machine", machine_id=MID, calibrator="tôi"),
                                tool("w2", "propose_update_machine", machine_id=MID2, calibrator="tôi"),
                                answer("Đã soạn 2 thao tác.")])
    s.ask("kế hoạch hiệu chuẩn tháng 11/2025")
    r = s.ask("2 máy đấy luôn cập nhật người hiệu chuẩn là tôi")
    kinds = sorted((s.tb.pending[i].kind, s.tb.pending[i].machine_id) for i in r["pending_ids"])
    assert kinds == [("update_machine", MID), ("update_machine", MID2)] and s.client.writes == []


@pytest.mark.parametrize("engine", ENGINES)
def test_write_outside_targets_not_confirmed(engine):
    t = _tables_with_ids()
    s = Session(engine, [tool("p1", "get_calibration_plan", month="2025-11"), answer("1 máy."),
                         tool("w1", "propose_update_machine", machine_id=MID2, calibrator="tôi"),
                         answer("Xong.")])
    s.client.tables["MSM_MACHINE_CALIB_JUDGE_GET_003"] = t["MSM_MACHINE_CALIB_JUDGE_GET_003"][:1]
    s.ask("kế hoạch hiệu chuẩn tháng 11/2025")
    r = s.ask("cập nhật người hiệu chuẩn là tôi")          # fallback: active_set == [MID]
    assert r["calls"][-1]["error"] == "NOT_CONFIRMED" and r["pending_ids"] == []
    assert f"Chưa soạn được cho máy {MID}" not in r["answer"]
    assert f"Chưa soạn thao tác cho máy {MID}." in r["answer"]


@pytest.mark.parametrize("engine", ENGINES)
def test_sixth_proposal_blocked(engine, monkeypatch):
    from domain.msm import context as cx
    monkeypatch.setattr(cx, "MAX_PROPOSALS_PER_TURN", 1)
    s = Session(engine, PLAN + [tool("w1", "propose_update_machine", machine_id=MID, calibrator="tôi"),
                                tool("w2", "propose_update_machine", machine_id=MID2, calibrator="tôi"),
                                answer("Xong.")])
    s.ask("kế hoạch hiệu chuẩn tháng 11/2025")
    r = s.ask("cả 2 luôn cập nhật người hiệu chuẩn là tôi")
    assert len(r["pending_ids"]) == 1 and r["calls"][-1]["error"] == "NOT_CONFIRMED"


@pytest.mark.parametrize("engine", ENGINES)
def test_unresolved_turn_asks_without_llm(engine):
    s = Session(engine, PLAN)                               # script ends after turn 1
    s.ask("kế hoạch hiệu chuẩn tháng 11/2025")
    r = s.ask("thêm người hiệu chuẩn là tôi nhé")
    assert r["answer"] == f'Bạn muốn thực hiện cho máy nào: {MID} hay {MID2}? Nói "cả 2" nếu áp dụng cho tất cả.'
    assert r["calls"] == [] and len(s.llm.calls) == 2


@pytest.mark.parametrize("engine", ENGINES)
def test_nudge_multi_names_targets(engine):
    s = Session(engine, PLAN + [answer("Bạn muốn vai trò gì?"),
                                tool("w1", "propose_update_machine", machine_id=MID, calibrator="tôi"),
                                answer("Xong.")])
    s.ask("kế hoạch hiệu chuẩn tháng 11/2025")
    s.ask("cả 2 luôn cập nhật người hiệu chuẩn là tôi")
    nudge = s.llm.calls[3]["messages"][-1]["content"]
    assert nudge == guards.NUDGE_MULTI.format(n=2, ids=f"{MID}, {MID2}")


def test_reset_clears_active_set(tmp_path):
    from domain.msm.service import AgentService
    import test_service
    svc = test_service._service(tmp_path, PLAN)
    client = FakeClient(_tables_with_ids(), username="admin")
    svc.ask(client, "admin:a", "kế hoạch hiệu chuẩn tháng 11/2025")
    svc.reset("admin:a")
    st = test_service._values(svc, "admin:a")
    assert st["active_set"] == [] and st["active_age"] == 0 and st["pending_intent"] == ""


@pytest.mark.parametrize("engine", ENGINES)
def test_asks_do_not_expire_active_set(engine):
    s = Session(engine, PLAN)
    s.ask("kế hoạch hiệu chuẩn tháng 11/2025")
    for _ in range(4):
        r = s.ask("cả 3 máy đó sửa luôn")
        assert r["answer"].startswith("Bạn muốn chọn 3 máy") and r["calls"] == []
    assert r["active_set"] == [MID, MID2] and len(s.llm.calls) == 2


def test_guard_wipes_pending_intent_only_when_pending_ids_non_empty():
    from domain.msm.graph import nodes
    from domain.msm.graph.state import Ctx
    tb = Toolbox(FakeClient(_tables_with_ids(), username="admin"))
    runtime = type("R", (), {"context": Ctx(tb, FakeLLM([]))})()

    # When pending_ids present: wipe
    st_write = {"answer": "Đã soạn", "calls": [{"tool": "propose_update_machine", "args": {}}],
                "pending_ids": ["act_1"], "targets": []}
    ret = nodes.guard(st_write, runtime)
    assert ret.get("pending_intent") == ""

    # When pending_ids empty: do not wipe
    st_no_write = {"answer": "Chỉ đọc thôi", "calls": [], "pending_ids": [], "targets": []}
    ret2 = nodes.guard(st_no_write, runtime)
    assert "pending_intent" not in ret2


def test_agent_wipes_pending_intent_on_write_composition():
    from domain.msm.agent import Agent
    tb = Toolbox(FakeClient(_tables_with_ids(), username="admin"))
    ag = Agent(tb, llm=FakeLLM([tool("w1", "propose_update_machine", machine_id=MID, calibrator="tôi"),
                                answer("Đã soạn.")]))
    orig_run = ag._run
    def _run_with_pending(*args, **kwargs):
        ag.pending_intent = "thêm người hiệu chuẩn là tôi nhé"
        return orig_run(*args, **kwargs)
    ag._run = _run_with_pending
    ag.ask(f"cập nhật máy {MID}")
    assert ag.pending_intent == ""



