import threading

import pytest
from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e import streaming
from domain.fivem1e.service import Fivem1eService
from fivem1e_fakes import BlockingLLM, FakeClient, ScriptedLLM, tool_call


def test_emit_raises_cancelled_before_llm_wait_and_tool_start():
    event = threading.Event()
    event.set()
    streaming.set_cancel(event)
    try:
        with pytest.raises(streaming.Cancelled):
            streaming.emit({"type": "llm_wait", "step": 0})
        with pytest.raises(streaming.Cancelled):
            streaming.emit({"type": "tool_start", "tool": "search_reports", "args": {}})
        streaming.emit({"type": "plan", "steps": []})
        streaming.emit({"type": "tool_end", "tool": "search_reports", "output": {}})
    finally:
        streaming.set_cancel(None)


def test_emit_is_noop_outside_a_graph():
    assert streaming.emit({"type": "llm_wait", "step": 0}) is None


def test_scripted_llm_accepts_summary_kwargs():
    llm = ScriptedLLM([{"content": "ok", "tool_calls": []}])
    llm.chat([{"role": "user", "content": "x"}], max_tokens=700, gate_timeout_s=1.0)
    assert llm.calls[0]["max_tokens"] == 700
    assert llm.calls[0]["gate_timeout_s"] == 1.0


def test_blocking_llm_blocks_only_the_chosen_call():
    started, release = threading.Event(), threading.Event()
    llm = BlockingLLM([{"content": "a", "tool_calls": []}], started, release, block_on_call=1)
    assert llm.chat([])["content"] == "a"
    assert not started.is_set()
    release.set()
    llm.chat([])
    assert started.is_set()
    assert len(llm.calls) == 2


def test_tool_call_helper_shape():
    call = tool_call("search_reports", {"keyword": "Hot press"})
    assert call == {
        "id": "call_search_reports",
        "type": "function",
        "function": {"name": "search_reports", "arguments": '{"keyword": "Hot press"}'},
    }


def _tool_then_answer() -> list[dict]:
    return [
        {"content": "", "tool_calls": [tool_call("search_reports", {"keyword": ""})]},
        {"content": "Có 4 báo cáo.", "tool_calls": []},
    ]


def _stream(thread_id: str) -> list[dict]:
    svc = Fivem1eService(llm=ScriptedLLM(_tool_then_answer()), checkpointer=MemorySaver())
    return list(svc.ask_stream(FakeClient(), thread_id, "Cho xem báo cáo"))


def test_stream_has_exactly_one_answer():
    events = _stream("u:one")

    assert [e["type"] for e in events] == [
        "plan", "llm_wait", "tool_start", "tool_end", "llm_wait", "answer", "done",
    ]
    answers = [e for e in events if e["type"] == "answer"]
    assert len(answers) == 1
    assert answers[0]["text"] == "Có 4 báo cáo."
    assert answers[0]["steps"] == ["Tra cứu báo cáo 5M1E"]
    assert [e["step"] for e in events if e["type"] == "llm_wait"] == [0, 1]


def test_done_payload_shape_unchanged():
    done = _stream("u:done")[-1]

    assert set(done) == {"type", "result"}
    assert set(done["result"]) == {"answer", "tool_calls", "steps", "pills", "views", "artifact"}
    assert done["result"]["answer"] == "Có 4 báo cáo."
    assert done["result"]["steps"] == ["Tra cứu báo cáo 5M1E"]
    call = done["result"]["tool_calls"][0]
    assert set(call) == {"tool", "args", "result"}
    assert call["tool"] == "search_reports"
    assert call["args"] == {"keyword": ""}
    assert call["result"]["matched"] == 4


def test_tool_end_keeps_output_field():
    events = _stream("u:output")
    start = next(e for e in events if e["type"] == "tool_start")
    end = next(e for e in events if e["type"] == "tool_end")

    assert start == {"type": "tool_start", "tool": "search_reports", "args": {"keyword": ""}}
    assert set(end) == {"type", "tool", "output"}
    assert end["tool"] == "search_reports"
    assert end["output"]["matched"] == 4
    assert end["output"]["reports"][0]["report_id"] == "PCB_5M1E_20260107_0400"


def test_stream_first_event_before_llm_returns():
    started, release = threading.Event(), threading.Event()
    llm = BlockingLLM([{"content": "Chào bạn.", "tool_calls": []}], started, release)
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    it = svc.ask_stream(FakeClient(), "u:first", "Xin chào")
    try:
        assert next(it) == {"type": "plan", "steps": ["tra cứu báo cáo", "trả lời"]}
        assert next(it) == {"type": "llm_wait", "step": 0}
        assert started.wait(2)
        assert llm.calls == []          # the LLM call has not returned yet
    finally:
        release.set()
    rest = list(it)

    assert [e["type"] for e in rest] == ["answer", "done"]


def test_stop_before_next_emit_cancels():
    started, release = threading.Event(), threading.Event()
    llm = BlockingLLM(_tool_then_answer(), started, release)
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    it = svc.ask_stream(FakeClient(), "u:stop", "Cho xem báo cáo")
    try:
        assert next(it)["type"] == "plan"
        assert next(it)["type"] == "llm_wait"
        assert started.wait(2)
        svc.stop("u:stop")
    finally:
        release.set()
    rest = list(it)

    assert rest == [{"type": "error", "code": "CANCELLED", "message": "Đã dừng theo yêu cầu"}]
    assert len(llm.calls) == 1


def test_stop_during_final_answer_call_cancels_before_answer():
    # Stop pressed while the LAST llm call (no tool call) is running: no checked emit happens
    # on llm -> guard -> answer, so answer_node itself must raise Cancelled before emitting.
    started, release = threading.Event(), threading.Event()
    llm = BlockingLLM(
        [{"content": "Tôi giúp tra cứu báo cáo 5M1E.", "tool_calls": []}], started, release)
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    it = svc.ask_stream(FakeClient(), "u:stop-final", "Chào bạn, bạn làm được gì?")
    try:
        assert next(it)["type"] == "plan"
        assert next(it)["type"] == "llm_wait"
        assert started.wait(2)
        svc.stop("u:stop-final")
    finally:
        release.set()
    rest = list(it)

    assert [e["type"] for e in rest] == ["error"]
    assert rest[0]["code"] == "CANCELLED"
    assert all(e["type"] != "answer" for e in rest)
    assert len(llm.calls) == 1


def test_done_payload_has_views_and_artifact():
    result = _stream("u:views")[-1]["result"]
    assert isinstance(result["views"], list)
    assert result["artifact"] is None
