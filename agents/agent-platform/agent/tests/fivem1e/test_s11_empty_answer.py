from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e import guards
from domain.fivem1e.guards import FALLBACK_NO_DATA
from domain.fivem1e.service import Fivem1eService
from fivem1e_fakes import FakeClient, ScriptedLLM, tool_call

BLANK = {"content": "", "tool_calls": []}


def test_guard_action_blank_answer():
    ga = guards.guard_action
    assert ga("Xin chào", "", tools_ran=True, retried=False) == "nudge"
    assert ga("Xin chào", "  \n", tools_ran=True, retried=True) == "fallback"
    assert ga("Xin chào", "", tools_ran=False, retried=False) == "nudge"
    assert ga("Xin chào", "", tools_ran=False, retried=False, followup_ask=True) == "fallback"


def test_blank_answer_after_tools_is_retried_once():
    llm = ScriptedLLM([
        {"content": "", "tool_calls": [tool_call("search_reports", {"keyword": ""})]},
        BLANK,
        {"content": "Có 4 báo cáo.", "tool_calls": []},
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    out = svc.ask(FakeClient(), "u:blank1", "Cho xem báo cáo")
    assert out["answer"] == "Có 4 báo cáo."
    assert llm.calls[2]["messages"][-1] == {"role": "user", "content": guards.blank_nudge_text()}
    assert "chưa gọi tool" not in guards.blank_nudge_text()


def test_blank_answer_twice_ends_in_fallback_never_empty():
    svc = Fivem1eService(llm=ScriptedLLM([BLANK]), checkpointer=MemorySaver())
    events = list(svc.ask_stream(FakeClient(), "u:blank2", "Xin chào"))
    answers = [e for e in events if e["type"] == "answer"]
    assert len(answers) == 1
    assert answers[0]["text"] == FALLBACK_NO_DATA
    assert events[-1]["type"] == "done"
    assert events[-1]["result"]["answer"] == FALLBACK_NO_DATA


def test_blank_answer_adds_no_empty_assistant_message():
    llm = ScriptedLLM([BLANK, {"content": "Chào bạn.", "tool_calls": []}])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    out = svc.ask(FakeClient(), "u:blank3", "Xin chào")
    assert out["answer"] == "Chào bạn."
    for call in llm.calls:
        for message in call["messages"]:
            if message["role"] == "assistant":
                assert message.get("content") or message.get("tool_calls")
