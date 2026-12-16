"""Tests for context budget prompt assembly and transcript context (phase 2 stream B)."""
from __future__ import annotations

import datetime as dt
import threading
import time
from unittest.mock import patch

import pytest

from agent_core import config
from domain.msm import config as msm_config
from domain.msm import rules, streaming
from domain.msm.actions import PendingAction, Step, to_dict
from domain.msm.llm import LLMBusy, LLM_GATE
from domain.msm.service import AgentService, _pending_cards_note
from domain.msm.tools import Toolbox
from conftest import _tables, MID
from fakes import FakeClient, FakeLLM


def _answer(content: str) -> dict:
    return {"content": content, "tool_calls": []}


def _factory(script: list[dict], captured_llms: list[FakeLLM]):
    def make():
        llm = FakeLLM(script)
        captured_llms.append(llm)
        return llm
    return make


def _make_pending_action(action_id: str, summary: str, created: str | None = None) -> PendingAction:
    return PendingAction(
        "update_machine",
        MID,
        summary,
        [Step("MSM_MACHINE_UPDATE_001", "update", {"machineId": MID, "model": "NEW_MODEL"}, "Cập nhật")],
        None,
        planner="plan_update_machine",
        params={"machine_id": MID, "model": "NEW_MODEL"},
        id=action_id,
        created=created or rules.now().isoformat(timespec="seconds"),
    )


def test_twenty_turn_recall(tmp_path):
    client = FakeClient(_tables())
    captured_llms: list[FakeLLM] = []

    script = []
    script.append(_answer("Xin chào, tôi là trợ lý MSM."))
    script.append(_answer("Đã ghi nhận mã bí mật SEC-9988."))
    for i in range(3, 20):
        script.append(_answer(f"Đã trả lời câu hỏi lượt {i}."))
    script.append(_answer("Mã bí mật là SEC-9988."))

    svc = AgentService(
        engine="graph",
        db_path=tmp_path / "threads.sqlite",
        kb=object(),
        llm_factory=_factory(script, captured_llms),
    )
    thread_id = svc.create_thread("admin", "Recall test")

    svc.ask(client, thread_id, "Xin chào")
    svc.ask(client, thread_id, "Ghi nhớ mã bí mật SEC-9988")
    for i in range(3, 20):
        svc.ask(client, thread_id, f"Câu hỏi lượt {i}")

    res = svc.ask(client, thread_id, "Mã bí mật lúc nãy là gì?")
    assert "SEC-9988" in res["answer"]

    llm = captured_llms[0]
    turn_20_call = llm.calls[19]
    prompt_contents = [str(m.get("content") or "") for m in turn_20_call["messages"]]
    assert any("SEC-9988" in c for c in prompt_contents), "Turn 2 fact missing from turn 20 prompt"


def test_prompt_contains_full_answers(tmp_path):
    client = FakeClient(_tables())
    captured_llms: list[FakeLLM] = []
    long_answer = "Dòng 1: Chi tiết thiết bị.\n" + ("Nội dung báo cáo chi tiết máy May11.\n" * 50)
    assert len(long_answer) > 1800

    script = [
        _answer(long_answer),
        _answer("Câu trả lời lượt 2"),
    ]
    svc = AgentService(
        engine="graph",
        db_path=tmp_path / "threads.sqlite",
        kb=object(),
        llm_factory=_factory(script, captured_llms),
    )
    thread_id = svc.create_thread("admin", "Full answer test")
    svc.ask(client, thread_id, "Xem chi tiết máy May11")
    svc.ask(client, thread_id, "Tiếp tục kiểm tra")

    llm = captured_llms[0]
    turn_2_call = llm.calls[1]
    prompt_contents = [str(m.get("content") or "") for m in turn_2_call["messages"]]
    assert any(long_answer.strip() in c for c in prompt_contents), "Full answer was truncated in prompt"


def test_confirm_prompt_uses_ctx(tmp_path):
    client = FakeClient(_tables())
    captured_llms: list[FakeLLM] = []
    script = [
        _answer("Xin chào, tôi sẵn sàng hỗ trợ."),
        _answer("Thao tác cập nhật đã hoàn tất thành công."),
    ]
    svc = AgentService(
        engine="graph",
        db_path=tmp_path / "threads.sqlite",
        kb=object(),
        llm_factory=_factory(script, captured_llms),
    )
    thread_id = svc.create_thread("admin", "Confirm ctx test")
    svc.ask(client, thread_id, "Lượt hỏi đầu tiên")

    tb, _ = svc._slot(thread_id, client)
    pa = _make_pending_action("act12345", "Cập nhật thiết bị May11")
    tb.pending["act12345"] = pa
    cfg = svc._cfg(thread_id)
    svc._graph.update_state(cfg, {"pending": {"act12345": to_dict(pa)}}, as_node="answer")

    res = svc.confirm(client, thread_id, "act12345")
    assert res is not None

    llm = captured_llms[0]
    confirm_llm_call = llm.calls[-1]
    messages = confirm_llm_call["messages"]
    assert any("Lượt hỏi đầu tiên" in str(m.get("content") or "") for m in messages)


def test_confirm_turn_never_summarises(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "AGENT_CONTEXT_BUDGET_TOKENS", 12000)
    monkeypatch.setattr(config, "AGENT_CONTEXT_RESERVE_TOKENS", 8000)
    monkeypatch.setattr(config, "AGENT_CONTEXT_SUMMARY_MIN_DROP_TOKENS", 50)
    monkeypatch.setattr(msm_config, "AGENT_CONTEXT_BUDGET_TOKENS", 12000)
    monkeypatch.setattr(msm_config, "AGENT_CONTEXT_RESERVE_TOKENS", 8000)
    monkeypatch.setattr(msm_config, "AGENT_CONTEXT_SUMMARY_MIN_DROP_TOKENS", 50)
    monkeypatch.setattr(msm_config, "AGENT_CONTEXT_BUDGET_TOKENS", 12000)
    monkeypatch.setattr(msm_config, "AGENT_CONTEXT_RESERVE_TOKENS", 8000)
    monkeypatch.setattr(msm_config, "AGENT_CONTEXT_SUMMARY_MIN_DROP_TOKENS", 50)

    client = FakeClient(_tables())
    captured_llms: list[FakeLLM] = []
    script = [
        _answer("A" * 1500),
        _answer("B" * 1500),
        _answer("C" * 1500),
        _answer("D" * 1500),
        _answer("Thao tác đã xong"),
    ]
    svc = AgentService(
        engine="graph",
        db_path=tmp_path / "threads.sqlite",
        kb=object(),
        llm_factory=_factory(script, captured_llms),
    )
    thread_id = svc.create_thread("admin", "Confirm no summary test")
    for i in range(4):
        svc.ask(client, thread_id, f"Turn {i} question")

    tb, _ = svc._slot(thread_id, client)
    pa = _make_pending_action("act99999", "Thao tác test")
    tb.pending["act99999"] = pa
    cfg = svc._cfg(thread_id)
    svc._graph.update_state(cfg, {"pending": {"act99999": to_dict(pa)}}, as_node="answer")

    calls_before = len(captured_llms[0].calls)
    svc.confirm(client, thread_id, "act99999")
    calls_after = len(captured_llms[0].calls)
    assert calls_after == calls_before + 1

    row = svc._index.execute("SELECT summary, summary_upto_id FROM threads_index WHERE thread_id=?", (thread_id,)).fetchone()
    assert row["summary"] is None
    assert (row["summary_upto_id"] or 0) == 0


def test_confirm_prompt_omits_note_for_the_confirmed_card(tmp_path):
    client = FakeClient(_tables())
    captured_llms: list[FakeLLM] = []
    script = [
        _answer("Sẵn sàng."),
        _answer("Đã xác nhận thẻ 1."),
    ]
    svc = AgentService(
        engine="graph",
        db_path=tmp_path / "threads.sqlite",
        kb=object(),
        llm_factory=_factory(script, captured_llms),
    )
    thread_id = svc.create_thread("admin", "Confirm note test")
    svc.ask(client, thread_id, "Chào")

    tb, _ = svc._slot(thread_id, client)
    card1 = _make_pending_action("card0001", "Cập nhật máy May01")
    card2 = _make_pending_action("card0002", "Cập nhật máy May02")
    tb.pending["card0001"] = card1
    tb.pending["card0002"] = card2
    cfg = svc._cfg(thread_id)
    svc._graph.update_state(
        cfg,
        {"pending": {"card0001": to_dict(card1), "card0002": to_dict(card2)}},
        as_node="answer",
    )

    svc.confirm(client, thread_id, "card0001")
    llm = captured_llms[0]
    confirm_call = llm.calls[-1]
    prompt_str = "\n".join(str(m.get("content") or "") for m in confirm_call["messages"])
    assert "card0002" in prompt_str
    assert "card0001: Cập nhật máy May01" not in prompt_str


def test_cancel_builds_no_context(tmp_path):
    client = FakeClient(_tables())
    captured_llms: list[FakeLLM] = []
    script = [_answer("Chào.")]
    svc = AgentService(
        engine="graph",
        db_path=tmp_path / "threads.sqlite",
        kb=object(),
        llm_factory=_factory(script, captured_llms),
    )
    thread_id = svc.create_thread("admin", "Cancel test")
    svc.ask(client, thread_id, "Chào")

    tb, _ = svc._slot(thread_id, client)
    card = _make_pending_action("card_can", "Hủy thẻ này")
    tb.pending["card_can"] = card
    cfg = svc._cfg(thread_id)
    svc._graph.update_state(cfg, {"pending": {"card_can": to_dict(card)}}, as_node="answer")

    calls_before = len(captured_llms[0].calls)
    with patch.object(svc, "_build_ctx", wraps=svc._build_ctx) as spy_build:
        ok = svc.cancel(client, thread_id, "card_can")
        assert ok is True
        assert spy_build.call_count == 0
    assert len(captured_llms[0].calls) == calls_before


def test_reset_cuts_model_context_but_keeps_transcript(tmp_path):
    client = FakeClient(_tables())
    captured_llms: list[FakeLLM] = []
    script = [
        _answer("Tôi nhớ bí mật XYZ789"),
        _answer("Chào lại sau reset"),
    ]
    svc = AgentService(
        engine="graph",
        db_path=tmp_path / "threads.sqlite",
        kb=object(),
        llm_factory=_factory(script, captured_llms),
    )
    thread_id = svc.create_thread("admin", "Reset test")
    svc.ask(client, thread_id, "Ghi nhớ XYZ789")

    # Explicit reset
    svc.reset(thread_id)

    # Next ask turn
    svc.ask(client, thread_id, "Chào lại")
    llm = captured_llms[0]
    turn_2_call = llm.calls[1]
    prompt_str = "\n".join(str(m.get("content") or "") for m in turn_2_call["messages"])
    assert "XYZ789" not in prompt_str

    # Transcript keeps the log
    thread_detail = svc.get_thread(thread_id)
    assert any("XYZ789" in m["content"] for m in thread_detail["messages"])


def test_idle_reset_keeps_model_context(tmp_path):
    client = FakeClient(_tables())
    captured_llms: list[FakeLLM] = []
    script = [
        _answer("Tôi nhớ máy May99"),
        _answer("Tôi vẫn biết May99"),
    ]
    svc = AgentService(
        engine="graph",
        db_path=tmp_path / "threads.sqlite",
        kb=object(),
        llm_factory=_factory(script, captured_llms),
    )
    thread_id = svc.create_thread("admin", "Idle reset test")
    svc.ask(client, thread_id, "Máy May99 đang bị hỏng")

    # Simulate 35 min idle
    stale_time = (rules.now() - dt.timedelta(minutes=35)).isoformat(timespec="seconds")
    with svc._index_lock:
        svc._index.execute("UPDATE threads_index SET updated_at=? WHERE thread_id=?", (stale_time, thread_id))
        svc._index.commit()

    # Next turn triggers _expire_if_stale (cut_context=False)
    svc.ask(client, thread_id, "Máy đó cần làm gì?")
    llm = captured_llms[0]
    turn_2_call = llm.calls[1]
    prompt_str = "\n".join(str(m.get("content") or "") for m in turn_2_call["messages"])
    assert "May99" in prompt_str


def test_summary_pinned_after_system_prompt(tmp_path):
    client = FakeClient(_tables())
    captured_llms: list[FakeLLM] = []
    script = [_answer("Chào bạn"), _answer("Chào bạn lần 2")]
    svc = AgentService(
        engine="graph",
        db_path=tmp_path / "threads.sqlite",
        kb=object(),
        llm_factory=_factory(script, captured_llms),
    )
    thread_id = svc.create_thread("admin", "Pinned summary test")
    with svc._index_lock:
        svc._index.execute(
            "UPDATE threads_index SET summary='Máy May11 đã bảo dưỡng xong', summary_upto_id=5 WHERE thread_id=?",
            (thread_id,),
        )
        svc._index.commit()

    tb, _ = svc._slot(thread_id, client)
    card = _make_pending_action("card_pin", "Thao tác chờ")
    tb.pending["card_pin"] = card
    cfg = svc._cfg(thread_id)
    svc._graph.update_state(cfg, {"pending": {"card_pin": to_dict(card)}}, as_node="answer")

    svc.ask(client, thread_id, "Tình hình sao rồi?")
    llm = captured_llms[0]
    msgs = llm.calls[0]["messages"]
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    assert "[Tóm tắt hội thoại trước đó]" in msgs[1]["content"]
    assert "Máy May11 đã bảo dưỡng xong" in msgs[1]["content"]
    assert msgs[2]["role"] == "assistant"
    assert msgs[2]["content"] == "Đã ghi nhận."
    assert msgs[-1]["role"] == "user"
    assert "Thẻ đang chờ xác nhận:" in msgs[-1]["content"]
    assert "không phải yêu cầu của người dùng" in msgs[-1]["content"]
    assert "Tình hình sao rồi?" in msgs[-1]["content"]


def test_summary_cleared_by_explicit_reset_not_by_idle_reset(tmp_path):
    client = FakeClient(_tables())
    svc = AgentService(
        engine="graph",
        db_path=tmp_path / "threads.sqlite",
        kb=object(),
        llm_factory=_factory([], []),
    )
    thread_id = svc.create_thread("admin", "Summary clear test")
    with svc._index_lock:
        svc._index.execute(
            "UPDATE threads_index SET summary='Tóm tắt mẫu', summary_upto_id=10 WHERE thread_id=?",
            (thread_id,),
        )
        svc._index.commit()

    # Idle reset does not clear
    svc._reset_locked(thread_id, cut_context=False)
    row = svc._index.execute("SELECT summary, summary_upto_id FROM threads_index WHERE thread_id=?", (thread_id,)).fetchone()
    assert row["summary"] == "Tóm tắt mẫu"
    assert row["summary_upto_id"] == 10

    # Explicit reset clears
    svc._reset_locked(thread_id, cut_context=True)
    row2 = svc._index.execute("SELECT summary, summary_upto_id FROM threads_index WHERE thread_id=?", (thread_id,)).fetchone()
    assert row2["summary"] is None
    assert row2["summary_upto_id"] == 0


def test_pending_card_note_is_present_then_gone(tmp_path):
    client = FakeClient(_tables())
    captured_llms: list[FakeLLM] = []
    script = [
        _answer("Đã xem thẻ"),
        _answer("Ghi nhận thẻ lần 2"),
        _answer("Sau khi huỷ thẻ"),
    ]
    svc = AgentService(
        engine="graph",
        db_path=tmp_path / "threads.sqlite",
        kb=object(),
        llm_factory=_factory(script, captured_llms),
    )
    thread_id = svc.create_thread("admin", "Pending note lifecycle")

    tb, _ = svc._slot(thread_id, client)
    card = _make_pending_action("card_life", "Cập nhật hạn kiểm")
    tb.pending["card_life"] = card
    cfg = svc._cfg(thread_id)
    svc._graph.update_state(cfg, {"pending": {"card_life": to_dict(card)}}, as_node="answer")

    svc.ask(client, thread_id, "Câu 1")
    llm = captured_llms[0]
    prompt_1 = llm.calls[0]["messages"][-1]["content"]
    assert "Thẻ đang chờ xác nhận:" in prompt_1
    assert "card_lif" in prompt_1

    svc.cancel(client, thread_id, "card_life")

    svc.ask(client, thread_id, "Câu 2")
    prompt_2 = llm.calls[1]["messages"][-1]["content"]
    assert "Thẻ đang chờ xác nhận:" not in prompt_2


def test_falls_back_to_history_window_when_ctx_absent():
    from agent_core.graph.nodes import prepare_node, HISTORY_WINDOW
    from agent_core.state import Ctx as CoreCtx

    tb_mock = Toolbox(FakeClient(_tables()), object())
    history = [{"role": "user", "content": f"U{i}"} for i in range(20)]
    state = {"input": {"text": "Câu mới"}, "history": history}

    runtime_mock = type("Runtime", (), {"context": CoreCtx(tb=tb_mock, llm=object(), ctx=None)})()
    res = prepare_node(state, runtime_mock)
    msgs = res["msgs"]
    # msgs has system (if any) + history[-12:] + user
    user_history_in_msgs = [m for m in msgs if m.get("content", "").startswith("U")]
    assert len(user_history_in_msgs) == HISTORY_WINDOW
    assert user_history_in_msgs[-1]["content"] == "U19"


def test_note_without_rows_keeps_history_fallback(tmp_path):
    client = FakeClient(_tables())
    captured_llms: list[FakeLLM] = []
    script = [_answer("Chào"), _answer("Chào lần 2")]
    svc = AgentService(
        engine="graph",
        db_path=tmp_path / "threads.sqlite",
        kb=object(),
        llm_factory=_factory(script, captured_llms),
    )
    thread_id = svc.create_thread("admin", "Legacy thread test")

    # Inject legacy history into checkpoint directly, no transcript rows
    old_history = [{"role": "user", "content": f"Old msg {i}"} for i in range(5)]
    cfg = svc._cfg(thread_id)
    svc._graph.update_state(cfg, {"history": old_history}, as_node="answer")

    # Add a pending card
    tb, _ = svc._slot(thread_id, client)
    card = _make_pending_action("legacy_card", "Thao tác trên thread cũ")
    tb.pending["legacy_card"] = card
    svc._graph.update_state(cfg, {"pending": {"legacy_card": to_dict(card)}}, as_node="answer")

    svc.ask(client, thread_id, "Câu hỏi mới")
    llm = captured_llms[0]
    msgs = llm.calls[0]["messages"]
    prompt_str = "\n".join(str(m.get("content") or "") for m in msgs)
    assert "Old msg 0" in prompt_str
    assert "Thẻ đang chờ xác nhận:" in prompt_str
    assert "legacy_c" in prompt_str


def test_append_failure_previous_turn_still_in_prompt(tmp_path):
    client = FakeClient(_tables())
    captured_llms: list[FakeLLM] = []
    script = [
        _answer("Câu trả lời 1"),
        _answer("Câu trả lời 2"),
    ]
    svc = AgentService(
        engine="graph",
        db_path=tmp_path / "threads.sqlite",
        kb=object(),
        llm_factory=_factory(script, captured_llms),
    )
    thread_id = svc.create_thread("admin", "Gap repair test")

    # First ask succeeds
    svc.ask(client, thread_id, "Câu hỏi 1")

    # Simulate transcript append failure: delete rows from transcript store
    with svc._transcript._lock:
        svc._transcript._conn.execute("DELETE FROM chat_messages WHERE thread_id=?", (thread_id,))
        svc._transcript._conn.commit()

    # Turn 2: state['answers'] contains turn 1, so gap repair recovers it into prompt
    svc.ask(client, thread_id, "Câu hỏi 2")
    llm = captured_llms[0]
    turn_2_msgs = llm.calls[1]["messages"]
    prompt_str = "\n".join(str(m.get("content") or "") for m in turn_2_msgs)
    assert "Câu hỏi 1" in prompt_str
    assert "Câu trả lời 1" in prompt_str


def test_confirm_proceeds_when_context_build_fails(tmp_path):
    tables = _tables()
    tables["MSM_MACHINE_GET_001"][0]["id"] = 1
    tables["MSM_MACHINE_GET_001"][0]["pic"] = "admin"
    client = FakeClient(tables)
    captured_llms: list[FakeLLM] = []
    script = [
        _answer("Thao tác thực thi thành công."),
    ]
    svc = AgentService(
        engine="graph",
        db_path=tmp_path / "threads.sqlite",
        kb=object(),
        llm_factory=_factory(script, captured_llms),
    )
    thread_id = svc.create_thread("admin", "Confirm build fail test")
    tb, _ = svc._slot(thread_id, client)
    from domain.msm import actions as msm_actions
    card = msm_actions.plan_update_machine(client, machine_id=MID, model="NEW_MODEL")
    tb.pending[card.id] = card
    cfg = svc._cfg(thread_id)
    svc._graph.update_state(cfg, {"pending": {card.id: to_dict(card)}}, as_node="answer")

    with patch.object(svc._transcript, "messages_tail", side_effect=RuntimeError("disk error")):
        res = svc.confirm(client, thread_id, card.id)
        assert res is not None
        assert res.get("result") is not None
        assert res.get("answer") == "Thao tác thực thi thành công."


def test_summary_cancel_is_reraised_and_gate_wait_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "AGENT_CONTEXT_BUDGET_TOKENS", 12000)
    monkeypatch.setattr(config, "AGENT_CONTEXT_RESERVE_TOKENS", 8000)
    monkeypatch.setattr(config, "AGENT_CONTEXT_SUMMARY_MIN_DROP_TOKENS", 50)
    monkeypatch.setattr(msm_config, "AGENT_CONTEXT_BUDGET_TOKENS", 12000)
    monkeypatch.setattr(msm_config, "AGENT_CONTEXT_RESERVE_TOKENS", 8000)
    monkeypatch.setattr(msm_config, "AGENT_CONTEXT_SUMMARY_MIN_DROP_TOKENS", 50)

    client = FakeClient(_tables())
    svc = AgentService(
        engine="graph",
        db_path=tmp_path / "threads.sqlite",
        kb=object(),
        llm_factory=_factory([_answer("A" * 6000), _answer("B" * 6000), _answer("Tóm tắt"), _answer("C" * 6000)], []),
    )
    thread_id = svc.create_thread("admin", "Cancel reraise test")
    svc.ask(client, thread_id, "Turn 1")
    svc.ask(client, thread_id, "Turn 2")
    svc.ask(client, thread_id, "Turn 3")

    # Test 1: streaming cancel is reraised
    cancel_evt = threading.Event()
    cancel_evt.set()
    streaming.set_cancel(cancel_evt)
    tb, _ = svc._slot(thread_id, client)
    try:
        with pytest.raises(streaming.Cancelled):
            svc._build_ctx(tb, thread_id, {"type": "ask"}, allow_summary=True)
    finally:
        streaming.set_cancel(None)

    # Test 2: gate wait bounded
    # Acquire all slots of LLM_GATE
    acquired = []
    for _ in range(config.LLM_SLOTS):
        acquired.append(LLM_GATE.acquire(timeout=0.1))
    try:
        t0 = time.perf_counter()
        ctx = svc._build_ctx(tb, thread_id, {"type": "ask"}, allow_summary=True)
        elapsed = time.perf_counter() - t0
        # Should wait at most ~1s slice, not 15s LLM_QUEUE_TIMEOUT_S
        assert elapsed < 3.0
        # Summary failed due to gate busy, but ctx build did not crash
        assert ctx is not None
    finally:
        for ok in acquired:
            if ok:
                LLM_GATE.release()


def test_summary_input_starts_after_reset_boundary(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "AGENT_CONTEXT_BUDGET_TOKENS", 12000)
    monkeypatch.setattr(config, "AGENT_CONTEXT_RESERVE_TOKENS", 8000)
    monkeypatch.setattr(config, "AGENT_CONTEXT_SUMMARY_MIN_DROP_TOKENS", 50)
    monkeypatch.setattr(msm_config, "AGENT_CONTEXT_BUDGET_TOKENS", 12000)
    monkeypatch.setattr(msm_config, "AGENT_CONTEXT_RESERVE_TOKENS", 8000)
    monkeypatch.setattr(msm_config, "AGENT_CONTEXT_SUMMARY_MIN_DROP_TOKENS", 50)

    client = FakeClient(_tables())
    captured_llms: list[FakeLLM] = []
    script = [
        _answer("A" * 1500),
        _answer("B" * 1500),
        _answer("C" * 1500),
        _answer("D" * 1500),
        _answer("Tóm tắt sau reset"),
        _answer("E" * 1500),
    ]
    svc = AgentService(
        engine="graph",
        db_path=tmp_path / "threads.sqlite",
        kb=object(),
        llm_factory=_factory(script, captured_llms),
    )
    thread_id = svc.create_thread("admin", "Reset boundary test")
    svc.ask(client, thread_id, "Before reset 1")
    svc.ask(client, thread_id, "Before reset 2")

    # Explicit reset cuts context
    svc.reset(thread_id)

    # Post reset turns
    svc.ask(client, thread_id, "After reset 1")
    svc.ask(client, thread_id, "After reset 2")

    # Check the summary call inputs
    llm = captured_llms[0]
    summary_calls = [c for c in llm.calls if any("Tóm tắt các lượt sau" in str(m.get("content")) for m in c["messages"])]
    if summary_calls:
        for sc in summary_calls:
            sc_str = "\n".join(str(m.get("content")) for m in sc["messages"])
            assert "Before reset" not in sc_str, "Summary input reached back before reset boundary!"


def test_summary_created_once_and_reused(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "AGENT_CONTEXT_BUDGET_TOKENS", 12000)
    monkeypatch.setattr(config, "AGENT_CONTEXT_RESERVE_TOKENS", 8000)
    monkeypatch.setattr(config, "AGENT_CONTEXT_SUMMARY_MIN_DROP_TOKENS", 50)
    monkeypatch.setattr(msm_config, "AGENT_CONTEXT_BUDGET_TOKENS", 12000)
    monkeypatch.setattr(msm_config, "AGENT_CONTEXT_RESERVE_TOKENS", 8000)
    monkeypatch.setattr(msm_config, "AGENT_CONTEXT_SUMMARY_MIN_DROP_TOKENS", 50)

    client = FakeClient(_tables())
    captured_llms: list[FakeLLM] = []
    script = [
        _answer("A" * 5000),
        _answer("B" * 5000),
        _answer("Tóm tắt lượt A"),  # summary call output
        _answer("Câu trả lời 3"),
        _answer("Câu trả lời 4"),
    ]
    svc = AgentService(
        engine="graph",
        db_path=tmp_path / "threads.sqlite",
        kb=object(),
        llm_factory=_factory(script, captured_llms),
    )
    thread_id = svc.create_thread("admin", "Summary reuse test")
    svc.ask(client, thread_id, "Q1")
    svc.ask(client, thread_id, "Q2")
    svc.ask(client, thread_id, "Q3")  # triggers summary

    llm = captured_llms[0]
    summary_calls_1 = [c for c in llm.calls if any("Tóm tắt các lượt sau" in str(m.get("content")) for m in c["messages"])]
    assert len(summary_calls_1) == 1

    # Q4 does not have enough newly dropped tokens to trigger a 2nd summary
    svc.ask(client, thread_id, "Q4")
    summary_calls_2 = [c for c in llm.calls if any("Tóm tắt các lượt sau" in str(m.get("content")) for m in c["messages"])]
    assert len(summary_calls_2) == 1, "Summary should have been reused, not called a second time"


def test_summary_failure_does_not_block_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "AGENT_CONTEXT_BUDGET_TOKENS", 12000)
    monkeypatch.setattr(config, "AGENT_CONTEXT_RESERVE_TOKENS", 8000)
    monkeypatch.setattr(config, "AGENT_CONTEXT_SUMMARY_MIN_DROP_TOKENS", 50)
    monkeypatch.setattr(msm_config, "AGENT_CONTEXT_BUDGET_TOKENS", 12000)
    monkeypatch.setattr(msm_config, "AGENT_CONTEXT_RESERVE_TOKENS", 8000)
    monkeypatch.setattr(msm_config, "AGENT_CONTEXT_SUMMARY_MIN_DROP_TOKENS", 50)

    client = FakeClient(_tables())
    captured_llms: list[FakeLLM] = []
    script = [
        _answer("A" * 1500),
        _answer("B" * 1500),
        _answer("Answer despite summary fail"),
    ]
    svc = AgentService(
        engine="graph",
        db_path=tmp_path / "threads.sqlite",
        kb=object(),
        llm_factory=_factory(script, captured_llms),
    )
    thread_id = svc.create_thread("admin", "Summary fail test")
    svc.ask(client, thread_id, "Q1")
    svc.ask(client, thread_id, "Q2")

    # Cause summary call to fail
    orig_chat = captured_llms[0].chat
    def failing_chat(messages, *args, **kwargs):
        if any("Tóm tắt các lượt sau" in str(m.get("content")) for m in messages):
            raise RuntimeError("Summary LLM exploded")
        return orig_chat(messages, *args, **kwargs)

    captured_llms[0].chat = failing_chat

    res = svc.ask(client, thread_id, "Q3")
    assert res["answer"] == "Answer despite summary fail"


def test_confirm_expired_card_no_llm_call(tmp_path):
    client = FakeClient(_tables())
    captured_llms: list[FakeLLM] = []
    svc = AgentService(
        engine="graph",
        db_path=tmp_path / "threads.sqlite",
        kb=object(),
        llm_factory=_factory([], captured_llms),
    )
    thread_id = svc.create_thread("admin", "Expired card test")
    tb, _ = svc._slot(thread_id, client)

    # Expired 2 hours ago
    expired_created = (rules.now() - dt.timedelta(hours=2)).isoformat(timespec="seconds")
    card = _make_pending_action("exp_card", "Thao tác đã hết hạn", created=expired_created)
    tb.pending["exp_card"] = card
    cfg = svc._cfg(thread_id)
    svc._graph.update_state(cfg, {"pending": {"exp_card": to_dict(card)}}, as_node="answer")

    res = svc.confirm(client, thread_id, "exp_card")
    # Expired card confirmation produces result with ok: False, error: EXPIRED
    assert res is not None
    assert res["result"]["ok"] is False
    assert res["result"]["error"] == "EXPIRED"
    # No LLM call was made
    if captured_llms:
        assert len(captured_llms[0].calls) == 0


def test_summary_type_error_logged_and_no_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "AGENT_CONTEXT_BUDGET_TOKENS", 12000)
    monkeypatch.setattr(config, "AGENT_CONTEXT_RESERVE_TOKENS", 8000)
    monkeypatch.setattr(config, "AGENT_CONTEXT_SUMMARY_MIN_DROP_TOKENS", 50)
    monkeypatch.setattr(msm_config, "AGENT_CONTEXT_BUDGET_TOKENS", 12000)
    monkeypatch.setattr(msm_config, "AGENT_CONTEXT_RESERVE_TOKENS", 8000)
    monkeypatch.setattr(msm_config, "AGENT_CONTEXT_SUMMARY_MIN_DROP_TOKENS", 50)

    client = FakeClient(_tables())
    captured_llms: list[FakeLLM] = []
    script = [
        _answer("A" * 5000),
        _answer("B" * 5000),
        _answer("Turn 3 regular answer"),
    ]
    svc = AgentService(
        engine="graph",
        db_path=tmp_path / "threads.sqlite",
        kb=object(),
        llm_factory=_factory(script, captured_llms),
    )
    thread_id = svc.create_thread("admin", "TypeError summary test")
    svc.ask(client, thread_id, "Q1")
    svc.ask(client, thread_id, "Q2")

    orig_chat = captured_llms[0].chat
    summary_chat_calls = 0

    def chat_raising_type_error(messages, *args, **kwargs):
        nonlocal summary_chat_calls
        if any("Tóm tắt các lượt sau" in str(m.get("content")) for m in messages):
            summary_chat_calls += 1
            raise TypeError("unexpected keyword argument 'gate_timeout_s'")
        return orig_chat(messages, *args, **kwargs)

    captured_llms[0].chat = chat_raising_type_error

    res = svc.ask(client, thread_id, "Q3")
    assert res["answer"] == "Turn 3 regular answer"
    assert summary_chat_calls == 1, "Expected exactly 1 summary chat call (no fallback retry)"


def test_no_message_after_first_is_system(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "AGENT_CONTEXT_BUDGET_TOKENS", 12000)
    monkeypatch.setattr(config, "AGENT_CONTEXT_RESERVE_TOKENS", 8000)
    monkeypatch.setattr(config, "AGENT_CONTEXT_SUMMARY_MIN_DROP_TOKENS", 50)
    monkeypatch.setattr(msm_config, "AGENT_CONTEXT_BUDGET_TOKENS", 12000)
    monkeypatch.setattr(msm_config, "AGENT_CONTEXT_RESERVE_TOKENS", 8000)
    monkeypatch.setattr(msm_config, "AGENT_CONTEXT_SUMMARY_MIN_DROP_TOKENS", 50)

    tables = _tables()
    tables["MSM_MACHINE_GET_001"][0]["id"] = 1
    tables["MSM_MACHINE_GET_001"][0]["pic"] = "admin"
    client = FakeClient(tables)
    captured_llms: list[FakeLLM] = []

    script = [
        _answer("A" * 5000),
        _answer("B" * 5000),
        _answer("Tóm tắt 1"),  # Summary call during Q3
        _answer("Câu 3"),
        _answer("Thao tác thành công"),  # Confirm answer
    ]
    svc = AgentService(
        engine="graph",
        db_path=tmp_path / "threads.sqlite",
        kb=object(),
        llm_factory=_factory(script, captured_llms),
    )
    thread_id = svc.create_thread("admin", "No system after first")
    svc.ask(client, thread_id, "Q1")
    svc.ask(client, thread_id, "Q2")
    svc.ask(client, thread_id, "Q3")

    from domain.msm import actions as msm_actions
    card = msm_actions.plan_update_machine(client, machine_id=MID, model="NEW_MODEL")
    tb, _ = svc._slot(thread_id, client)
    tb.pending[card.id] = card
    cfg = svc._cfg(thread_id)
    svc._graph.update_state(cfg, {"pending": {card.id: to_dict(card)}}, as_node="answer")

    svc.confirm(client, thread_id, card.id)

    llm = captured_llms[0]
    assert len(llm.calls) >= 4
    for idx, call in enumerate(llm.calls):
        msgs = call["messages"]
        for m_idx, m in enumerate(msgs[1:], start=1):
            assert m.get("role") != "system", (
                f"Call {idx} has system role at index {m_idx}: {m}"
            )
        assert msgs[1]["role"] == "user", f"Call {idx} first non-system message is not user: {msgs[1]}"


def test_note_declares_independent_request(tmp_path):
    client = FakeClient(_tables())
    captured_llms: list[FakeLLM] = []
    script = [_answer("Chào")]
    svc = AgentService(
        engine="graph",
        db_path=tmp_path / "threads.sqlite",
        kb=object(),
        llm_factory=_factory(script, captured_llms),
    )
    thread_id = svc.create_thread("admin", "Independent note test")
    tb, _ = svc._slot(thread_id, client)
    card = _make_pending_action("c1", "Thao tác chờ")
    tb.pending["c1"] = card
    cfg = svc._cfg(thread_id)
    svc._graph.update_state(cfg, {"pending": {"c1": to_dict(card)}}, as_node="answer")

    svc.ask(client, thread_id, "Thông tin máy May11")
    llm = captured_llms[0]
    user_prompt = llm.calls[0]["messages"][-1]["content"]
    assert "không phải yêu cầu của người dùng" in user_prompt
    assert "yêu cầu mới và độc lập" in user_prompt
    assert "\n" not in user_prompt.split("\n\n")[0], "Note header must be on a single line without newlines"



