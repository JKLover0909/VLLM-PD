"""SC3/SC4: doc grounding in both engines (design §6 Q-C, Q-D)."""
import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from conftest import MID, _tables
from fakes import FakeClient, FakeLLM, StubKB
from domain.msm import streaming
from domain.msm import guards
from domain.msm.tools import Toolbox


def hit(chat="none", topic="trace-diagram-capability", text="Vào menu Sơ đồ dẫn chuẩn, bấm Thêm."):
    return {"id": topic, "topic": topic, "source": f"topics/{topic}.md", "section": "T > A", "text": text,
            "chat": chat, "url": "/app/msm-machine/msm-calib-trace-diagram", "aliases": [],
            "score": 5.0, "coverage": 1.0, "matched": 3}


DOCS_REC = {"tool": "search_docs", "args": {"query": "q"}, "error": None, "origin": "docs"}


def test_strip_screen_prefix():
    assert guards.strip_screen_prefix("[Màn hình hiện tại: ? — máy đang mở: AGENT-T01]\nSơ đồ ở đâu") == "Sơ đồ ở đâu"
    assert guards.strip_screen_prefix("Sơ đồ ở đâu") == "Sơ đồ ở đâu"
    # Single-line prefix (no trailing text) must not leak into marker/linking checks.
    assert guards.strip_screen_prefix("[Màn hình hiện tại: ? — máy đang mở: M-1]") == ""
    assert guards.has_coreference_marker("[Màn hình hiện tại: ? — máy đang mở: M-1]") is False
    assert guards.sanitize_screen_param("M1]\n[fake") is None
    assert guards.sanitize_screen_param("AGENT-T01") == "AGENT-T01"


@pytest.mark.parametrize("text,expected", [
    ("chỗ nào lưu cert của JQA", True), ("cho nao luu cert", True), ("tại sao báo lỗi", True), ("o dau", True),
    ("Quy trình phán định", True), ("Cách phán định kết quả", True), ("kho dau", False), ("Tình hình thiết bị đo hôm nay thế nào?", False),
    ("máy nào quá hạn", False), ("thêm năng lực hiệu chuẩn", False)])
def test_has_doc_question(text, expected):
    assert guards.has_doc_question(text) is expected


@pytest.mark.parametrize("s", ["có 3 máy", "15 thiết bị đang quá hạn", "không có thiết bị nào quá hạn",
                               "danh sách gồm 12 máy", "tổng cộng 7 thiết bị", "Tổng số máy: 15 thiết bị",
                               "Hệ thống hiện có **29 thiết bị** đang theo dõi.", "Tổng số thiết bị là 15.",
                               "Tổng số máy: 15", "có tất cả 15 máy", "tổng cộng **7** máy",
                               "**10 máy** đang quá hạn"])
def test_data_claim_matches(s):
    assert guards.DATA_CLAIM.search(s)


@pytest.mark.parametrize("s", ["mỗi lần chỉ nhập 1 máy", "45 ngày", "08:00", "kỳ 3", "có 2 cách nhập",
                               "có tất cả 3 bước", "tổng cộng 2 cách"])
def test_data_claim_ignores(s):
    assert not guards.DATA_CLAIM.search(s)


def test_create_intent_where_question_is_not_forced():
    assert guards.should_fallback_create_form("thêm máy ở đâu") is False
    assert guards.should_fallback_create_form("chỗ nào thêm thiết bị") is False
    assert guards.should_fallback_create_form("thêm máy") is True
    assert guards.nudge_message("thêm máy ở đâu") == guards.NUDGE


def test_nudge_message_has_docs():
    assert guards.nudge_message("máy nào quá hạn", has_docs=True) == guards.NUDGE_DATA
    assert guards.nudge_message("thêm máy", has_docs=True) == guards.NUDGE_CREATE
    assert guards.nudge_message("máy nào quá hạn") == guards.NUDGE


def test_should_nudge_doc_grounded():
    assert guards.should_nudge("tại sao phán định báo lỗi", "Vì chưa hiệu chuẩn.", [], doc_grounded=True) is False
    assert guards.should_nudge("tại sao phán định báo lỗi", "Vì chưa hiệu chuẩn.", []) is True


def test_fake_action_doc_grounded():
    out = {"answer": "Vào màn hình Sơ đồ dẫn chuẩn.", "tool_calls": [DOCS_REC], "pending_ids": []}
    assert guards.fake_action("thêm năng lực hiệu chuẩn", out, doc_grounded=True) is False
    assert guards.fake_action("thêm năng lực hiệu chuẩn", out) is True          # docs call does not count
    claim = {**out, "answer": "Hiện có 3 máy quá hạn."}
    assert guards.fake_action("thêm năng lực hiệu chuẩn", claim, doc_grounded=True) is True


def test_fake_action_catches_bold_count_on_grounded_turn():
    out = {"answer": "Hệ thống hiện có **29 thiết bị** đang theo dõi.",
           "tool_calls": [{"tool": "search_docs", "args": {"query": "có bao nhiêu thiết bị"}, "error": None,
                           "origin": "docs"}],
           "pending_ids": []}
    assert guards.fake_action("có bao nhiêu thiết bị", out, doc_grounded=True) is True


from domain.msm.graph.docs import doc_grounding


def _tb(kb):
    return Toolbox(FakeClient(_tables()), kb=kb)


def test_helper_injects_and_grounds():
    msgs, rec, grounded = doc_grounding(_tb(StubKB([hit()])), "thêm năng lực hiệu chuẩn", [])
    assert rec == {"tool": "search_docs", "args": {"query": "thêm năng lực hiệu chuẩn"}, "error": None, "origin": "docs"}
    tc = msgs[0]["tool_calls"][0]
    assert msgs[0]["role"] == "assistant" and tc["id"] == "docs0" and tc["function"]["name"] == "search_docs"
    assert json.loads(tc["function"]["arguments"]) == {"query": "thêm năng lực hiệu chuẩn"}
    assert msgs[1]["role"] == "tool" and msgs[1]["tool_call_id"] == "docs0"
    assert json.loads(msgs[1]["content"])["chunks"][0]["topic"] == "trace-diagram-capability"
    assert grounded is True


@pytest.mark.parametrize("text,hits,linked", [
    ("thêm máy", [hit("write", "machine-list")], []),                         # create intent, no question
    ("nhập theo chứng chỉ cho máy AGENT-T01", [hit()], [MID]),                 # CERT_WRITE
    ("thêm năng lực hiệu chuẩn", [], []),                                      # no hits
    ("thêm năng lực hiệu chuẩn", [{**hit(), "coverage": 0.0}], []),           # not confident
    ("Máy AGENT-T01 đang ở bước nào", [hit("write", "machine-detail-calibration")], [MID]),   # linked + not none
])
def test_helper_skips(text, hits, linked):
    assert doc_grounding(_tb(StubKB(hits)), text, linked) == ([], None, False)


def test_helper_linked_none_hit_injected_not_grounded():
    msgs, rec, grounded = doc_grounding(_tb(StubKB([hit()])), "Sơ đồ dẫn chuẩn ở đâu", [MID])
    assert rec is not None and grounded is False


def test_helper_read_hit_needs_question_marker():
    assert doc_grounding(_tb(StubKB([hit("read", "dashboard")])), "máy nào quá hạn", [])[2] is False
    assert doc_grounding(_tb(StubKB([hit("read", "msa-plan-judgement")])), "màn hình kế hoạch MSA ở đâu", [])[2] is True


def test_helper_errors():
    assert doc_grounding(_tb(StubKB(raises=RuntimeError("x"))), "Sơ đồ dẫn chuẩn ở đâu", []) == ([], None, False)
    broken = {k: v for k, v in hit().items() if k != "chat"}                  # schema error after search
    assert doc_grounding(_tb(StubKB([broken])), "Sơ đồ dẫn chuẩn ở đâu", []) == ([], None, False)
    assert doc_grounding(_tb(StubKB([{**hit(), "url": 5}])), "Sơ đồ dẫn chuẩn ở đâu", []) == ([], None, False)
    assert doc_grounding(_tb(object()), "Sơ đồ dẫn chuẩn ở đâu", []) == ([], None, False)
    with pytest.raises(streaming.Cancelled):
        doc_grounding(_tb(StubKB(raises=streaming.Cancelled())), "Sơ đồ dẫn chuẩn ở đâu", [])


def test_docs_message_size_capped():
    msgs, _, _ = doc_grounding(_tb(StubKB([hit(text="x" * 2000) for _ in range(5)])), "thêm năng lực hiệu chuẩn", [])
    assert len(msgs[1]["content"]) <= 7000


from domain.msm.graph.build import build_graph
from domain.msm.graph.state import Ctx, load_tb

ENGINES = ["graph", "legacy"]
PAD = [{"content": "Không rõ.", "tool_calls": []}] * 6


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    from domain.msm import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)


def answer(text):
    return {"content": text, "tool_calls": []}


def tool(cid, name, **args):
    return {"content": "", "tool_calls": [{"id": cid, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]}


def ids(messages):
    return [tc["id"] for m in messages for tc in m.get("tool_calls") or []]


def run(engine, text, script, hits=None, kb=None):
    tb = Toolbox(FakeClient(_tables(), username="admin"), kb=kb if kb is not None else StubKB(hits))
    llm = FakeLLM(script)
    if engine == "legacy":
        from domain.msm.agent import Agent
        ag = Agent(tb, llm=llm)
        out = ag.ask(text)
        return {"answer": out["answer"], "calls": out["tool_calls"], "history": ag.history, "llm": llm, "state": None}
    graph = build_graph(InMemorySaver())
    cfg = {"configurable": {"thread_id": "t"}, "recursion_limit": 80}
    load_tb(tb, graph.get_state(cfg).values)
    tb.llm = llm
    st = graph.invoke({"input": {"type": "ask", "text": text}}, config=cfg, context=Ctx(tb, llm), durability="exit")
    return {"answer": st["answer"], "calls": st["calls"], "history": st["history"], "llm": llm, "state": st}


GROUNDED = [("thêm năng lực hiệu chuẩn", "none"), ("thêm năng lực hiệu chỉnh", "none"),
            ("them nang luc hieu chuan", "none"), ("thêm thiết bị mới cần nhập gì", "write"),
            ("thêm máy ở đâu", "write"), ("màn hình kế hoạch MSA ở đâu", "read"),
            ("tại sao bấm Phán định báo chưa hiệu chuẩn", "write")]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("text,chat", GROUNDED)
def test_grounded_answer_kept(engine, text, chat):
    r = run(engine, text, [answer("Vào màn hình Sơ đồ dẫn chuẩn.")], hits=[hit(chat)])
    assert r["calls"][0]["tool"] == "search_docs" and r["calls"][0]["origin"] == "docs"
    assert len(r["llm"].calls) == 1                                   # no force_tool, no retry
    assert "docs0" in ids(r["llm"].calls[0]["messages"])
    assert r["answer"] == "Vào màn hình Sơ đồ dẫn chuẩn."


@pytest.mark.parametrize("engine", ENGINES)
def test_create_without_question_opens_form(engine):
    r = run(engine, "thêm máy", [answer("Bạn cung cấp mã máy."), answer("Bạn cung cấp mã máy."),
                                 answer("Đã mở form Thêm thiết bị.")], hits=[hit("write", "machine-list")])
    assert all("docs0" not in ids(c["messages"]) for c in r["llm"].calls)
    assert [c["tool"] for c in r["calls"]] == ["prepare_form"]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("text", ["Phán định AGENT-T01 là Đạt", "chuyển máy AGENT-T01 sang Scrap"])
def test_linked_write_turn_no_docs_and_nudged(engine, text):
    r = run(engine, text, PAD, hits=[hit("write", "machine-detail-calibration")])
    assert "docs0" not in ids(r["llm"].calls[0]["messages"])
    assert r["llm"].calls[1]["messages"][-1]["content"] == guards.NUDGE
    assert r["answer"] == guards.FAKE_FALLBACK                        # linked turn keeps the old fallback


@pytest.mark.parametrize("engine", ENGINES)
def test_data_question_read_hit_count_claim_falls_back(engine):
    r = run(engine, "máy nào quá hạn", [answer("Có 5 máy quá hạn.")] * 6, hits=[hit("read", "dashboard")])
    assert r["llm"].calls[1]["messages"][-1]["content"] == guards.NUDGE_DATA
    assert r["answer"] == guards.FAKE_FALLBACK_GENERIC
    assert r["history"][-1]["content"] == guards.FALLBACK_HISTORY


@pytest.mark.parametrize("engine", ENGINES)
def test_data_claim_on_none_hit_still_falls_back(engine):
    r = run(engine, "máy nào quá hạn", [answer("Có 5 máy quá hạn.")] * 6, hits=[hit("none", "navigation-overview")])
    assert r["answer"] == guards.FAKE_FALLBACK_GENERIC


@pytest.mark.parametrize("engine", ENGINES)
def test_data_question_none_hit_not_grounded(engine):
    # Data turns are protected by SC1 (no confident `none` hit on data negatives); a weak hit is not injected,
    # so today's nudge forces the read tool (design §12 plan round 1).
    weak = {**hit("none", "navigation-overview"), "matched": 1}
    r = run(engine, "máy nào quá hạn", [answer("Cần tra cứu danh sách."), tool("c1", "search_machines"),
                                        answer("Có 1 máy.")], hits=[weak])
    assert [c["tool"] for c in r["calls"]] == ["search_machines"]
    assert r["llm"].calls[1]["messages"][-1]["content"] == guards.NUDGE


@pytest.mark.parametrize("engine", ENGINES)
def test_unlinked_write_claim_still_caught(engine):
    claim = answer("Đã soạn thao tác phán định, chờ người dùng xác nhận.")
    r = run(engine, "phán định lô này đạt", [claim] * 6, hits=[hit("none", "judge-before-calibration")])
    assert r["calls"][0]["tool"] == "search_docs"
    assert len(r["llm"].calls) == 2                                   # grounded: no nudge; claim -> one retry
    assert r["answer"] == guards.FAKE_FALLBACK_GENERIC


@pytest.mark.parametrize("engine", ENGINES)
def test_docs_only_retry_keeps_docs(engine):
    r = run(engine, "thêm năng lực hiệu chuẩn",
            [answer("Đã soạn thao tác, chờ người dùng xác nhận."), answer("Vào màn hình Sơ đồ dẫn chuẩn.")],
            hits=[hit()])
    assert len(r["llm"].calls) == 2
    assert ids(r["llm"].calls[-1]["messages"]) == ["docs0"]
    assert r["calls"][0]["tool"] == "search_docs"
    assert r["answer"] == "Vào màn hình Sơ đồ dẫn chuẩn."


@pytest.mark.parametrize("engine", ENGINES)
def test_r1_read_hit_not_grounded_gets_nudge_data(engine):
    r = run(engine, "Tình hình thiết bị đo hôm nay thế nào?",
            [answer("Hôm nay có 3 máy quá hạn."), tool("c1", "get_overview"), answer("Có 1 máy quá hạn.")],
            hits=[hit("read", "dashboard")])
    assert "docs0" in ids(r["llm"].calls[0]["messages"])
    assert r["llm"].calls[1]["messages"][-1]["content"] == guards.NUDGE_DATA
    assert [c["tool"] for c in r["calls"]] == ["search_docs", "get_overview"]
    if r["state"] is not None:
        assert r["state"]["doc_grounded"] is False and r["state"]["has_docs"] is True


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("text,hits", [
    ("Sơ đồ dẫn chuẩn ở đâu", []),
    ("Máy AGENT-T01 đang ở bước nào", [hit("write", "machine-detail-calibration")]),
    ("Máy AGENT-T01 hạn khi nào", [hit("read", "machine-list")])])
def test_no_injection_cases(engine, text, hits):
    r = run(engine, text, [tool("c1", "get_machine_detail", machine_id=MID), answer("Máy AGENT-T01 hạn 01/12/2026.")],
            hits=hits)
    assert "docs0" not in ids(r["llm"].calls[0]["messages"])
    assert "search_docs" not in [c["tool"] for c in r["calls"]]


@pytest.mark.parametrize("engine", ENGINES)
def test_cancel_during_docs_propagates(engine):
    with pytest.raises(streaming.Cancelled):
        run(engine, "thêm năng lực hiệu chuẩn", PAD, kb=StubKB(raises=streaming.Cancelled()))


@pytest.mark.parametrize("engine", ENGINES)
def test_kb_error_turn_continues(engine):
    r = run(engine, "Sơ đồ dẫn chuẩn ở đâu", [answer("Ở menu Quản lý thiết bị.")],
            kb=StubKB(raises=RuntimeError("index broken")))
    assert r["answer"] == "Ở menu Quản lý thiết bị." and r["calls"] == []


class _StopDuringSearch(StubKB):
    """Người dùng bấm Dừng trong lúc tra tài liệu."""

    def __init__(self, svc, tid):
        super().__init__([hit()])
        self.svc, self.tid = svc, tid

    def search(self, query, k=5):
        self.svc.stop(self.tid)
        return super().search(query, k)


def _svc(tmp_path, kb, script):
    from domain.msm.service import AgentService
    return AgentService(engine="graph", db_path=tmp_path / "threads.sqlite", kb=kb,
                        llm_factory=lambda: FakeLLM(script))


def test_stream_events_for_docs_step(tmp_path):
    svc = _svc(tmp_path, StubKB([hit()]), [answer("Vào màn hình Sơ đồ dẫn chuẩn.")])
    events = list(svc.ask_stream(FakeClient(_tables(), username="admin"), "admin:a", "thêm năng lực hiệu chuẩn"))
    assert [e["type"] for e in events] == ["tool_start", "tool_end", "llm_wait", "answer", "done"]
    assert events[0]["tool"] == "search_docs" and events[1]["error"] is None


def test_stop_during_docs_step_cancels_turn(tmp_path):
    svc = _svc(tmp_path, None, [answer("không được tới đây")])
    svc.kb = _StopDuringSearch(svc, "admin:a")
    events = list(svc.ask_stream(FakeClient(_tables(), username="admin"), "admin:a", "thêm năng lực hiệu chuẩn"))
    assert events[-1]["type"] == "error" and events[-1]["code"] == "CANCELLED"
    assert not [e for e in events if e["type"] in ("answer", "done")]


def test_graph_workflow_retry_keeps_docs_and_plan(clock):
    r = run("graph", "có việc gì bị kẹt không và so sánh các bộ phận",
            [answer("Đã soạn thao tác, chờ người dùng xác nhận."), answer("Tóm tắt.")], hits=[hit("read", "dashboard")])
    assert ids(r["llm"].calls[-1]["messages"]) == ["docs0", "plan0", "plan1"]
    assert [c["tool"] for c in r["calls"]] == ["search_docs", "get_stuck_items", "compare_groups"]
    assert all("id" not in c for c in r["calls"])


def test_prompt_uses_injected_docs():
    from domain.msm.prompts import SYSTEM
    assert "Nếu lượt này đã có kết quả search_docs thì dùng nó, không gọi lại" in SYSTEM
    assert "dùng kết quả search_docs đã có, nếu chưa có thì gọi search_docs" in SYSTEM
    assert "gọi ngay search_docs" not in SYSTEM


def test_nudge_multi_and_should_nudge_targets():
    assert guards.should_nudge("2 máy đấy luôn", "Bạn muốn vai trò gì?", [], targets=["A", "B"]) is True
    assert guards.nudge_message("2 máy đấy luôn", targets=["A", "B"]) == guards.NUDGE_MULTI.format(n=2, ids="A, B")


def test_doc_grounding_skipped_with_targets():
    kb = StubKB([hit()])
    assert doc_grounding(_tb(kb), "cả 2 luôn cập nhật hết đầy đủ", [], targets=["A", "B"]) == ([], None, False)
    assert kb.queries == []


def test_them_nang_luc_still_grounded_with_memory():
    _, rec, grounded = doc_grounding(_tb(StubKB([hit()])), "thêm năng lực hiệu chuẩn", [], targets=[])
    assert rec is not None and grounded is True


def test_doc_grounding_skipped_on_followup_and_temporal():
    # "tháng trước thì sao" là câu nối tiếp (FOLLOWUP_WORDS) và không phải câu hỏi tài liệu.
    assert doc_grounding(_tb(StubKB([hit()])), "tháng trước thì sao", []) == ([], None, False)


@pytest.mark.parametrize("query", [
    "máy nào cũng được",
    "tra cứu cho tôi thông tin của một máy bất kỳ",
    "cho tôi xem 1 máy bất kỳ",
    "xem máy ngẫu nhiên",
    "chọn đại một máy",
    "con nào cũng được",
])
def test_doc_grounding_skipped_on_arbitrary_machine_queries(query):
    # Feedback #7 / ISSUE-018: yêu cầu máy bất kỳ/ngẫu nhiên không được ép search_docs.
    assert doc_grounding(_tb(StubKB([hit()])), query, []) == ([], None, False)


def test_call_tool_fence(tb):
    guards.start_turn(tb, "x", targets=["AGENT-T02"])
    out = guards.call_tool(tb, "propose_change_status", {"machine_id": MID, "status": "Scrap"})
    assert out["error"] == "NOT_CONFIRMED" and tb.pending == {}
    guards.start_turn(tb, "x")
    out = guards.call_tool(tb, "propose_change_status", {"machine_id": MID, "status": "Scrap"})
    assert out.get("action_id") and tb.turn_proposals == 1
