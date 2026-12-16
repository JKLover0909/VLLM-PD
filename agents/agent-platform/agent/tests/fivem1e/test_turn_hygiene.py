from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e import guards
from domain.fivem1e.prompts import SYSTEM_PROMPT
from domain.fivem1e.service import Fivem1eService
from fivem1e_fakes import FakeClient, ScriptedLLM


def _say(text: str) -> dict:
    return {"content": text, "tool_calls": []}


def test_fallback_answer_is_not_stored_in_transcript():
    llm = ScriptedLLM([_say("Có 3 báo cáo mới."), _say("Có 5 báo cáo mới."), _say("Chào bạn.")])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    out = svc.ask(FakeClient(), "u:nofb", "Còn gì mới không?")
    assert out["answer"] == guards.FALLBACK_NO_DATA
    assert svc._transcript.messages("u:nofb") == []

    svc.ask(FakeClient(), "u:nofb", "Xin chào")

    assert [m["content"] for m in llm.calls[-1]["messages"][1:]] == ["Xin chào"]
    assert [(r["role"], r["content"]) for r in svc._transcript.messages("u:nofb")] == [
        ("user", "Xin chào"), ("assistant", "Chào bạn."),
    ]


def test_fallback_stream_still_emits_one_answer_and_done():
    llm = ScriptedLLM([_say("Có 3 báo cáo mới."), _say("Có 5 báo cáo mới.")])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    events = list(svc.ask_stream(FakeClient(), "u:nofb-stream", "Còn gì mới không?"))

    answers = [e for e in events if e["type"] == "answer"]
    assert len(answers) == 1 and answers[0]["text"] == guards.FALLBACK_NO_DATA
    assert events[-1]["result"]["answer"] == guards.FALLBACK_NO_DATA
    assert svc._transcript.messages("u:nofb-stream") == []


def test_prompt_requires_current_turn_tool_data():
    assert "lượt hiện tại" in SYSTEM_PROMPT
    assert "không chép lại số liệu" in SYSTEM_PROMPT
