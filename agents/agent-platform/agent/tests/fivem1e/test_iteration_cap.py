from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e.graph.nodes import MAX_ITERATIONS
from domain.fivem1e.guards import FALLBACK_NO_DATA
from domain.fivem1e.service import Fivem1eService
from fivem1e_fakes import FakeClient, ScriptedLLM, tool_call

LOOP = {"content": "", "tool_calls": [tool_call("search_reports", {"keyword": "may"})]}


def test_iteration_cap_with_pending_calls_returns_fallback():
    llm = ScriptedLLM([LOOP])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    out = svc.ask(FakeClient(), "u:cap", "Cho tôi biết về máy")

    assert out["answer"] == FALLBACK_NO_DATA
    assert len(llm.calls) == MAX_ITERATIONS + 1
    # S9: the same call again in a later round is refused (TOO_MANY_CALLS), so it runs once.
    assert len(out["tool_calls"]) == 1


def test_iteration_cap_stream_emits_one_fallback_answer():
    svc = Fivem1eService(llm=ScriptedLLM([LOOP]), checkpointer=MemorySaver())

    events = list(svc.ask_stream(FakeClient(), "u:cap-stream", "Cho tôi biết về máy"))

    answers = [e for e in events if e["type"] == "answer"]
    assert [a["text"] for a in answers] == [FALLBACK_NO_DATA]
    assert events[-1]["type"] == "done"
    assert events[-1]["result"]["answer"] == FALLBACK_NO_DATA
    assert svc._transcript.messages("u:cap-stream") == []
