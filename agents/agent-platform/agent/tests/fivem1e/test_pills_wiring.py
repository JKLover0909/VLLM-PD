import re

from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e.service import Fivem1eService
from fivem1e_fakes import FakeClient, ScriptedLLM, tool_call


def _search_script() -> list[dict]:
    return [
        {"content": "", "tool_calls": [tool_call("search_reports", {"keyword": ""})]},
        {"content": "Có 4 báo cáo.", "tool_calls": []},
    ]


def _answer_script() -> list[dict]:
    return [{"content": "Tôi giúp tra cứu báo cáo 5M1E.", "tool_calls": []}]


def _stream(llm: ScriptedLLM, thread_id: str, message: str) -> list[dict]:
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    return list(svc.ask_stream(FakeClient(), thread_id, message))


def _rid_and_pills(events: list[dict]) -> tuple[str, list[str]]:
    end = next(e for e in events if e["type"] == "tool_end")
    rid = end["output"]["reports"][0]["report_id"]
    assert re.fullmatch(r"PCB_5M1E_\d{8}_\d{4}", rid)
    return rid, [f"Chi tiết báo cáo {rid}", f"Mốc thời gian báo cáo {rid}"]


def test_search_turn_carries_detail_and_timeline_pills():
    events = _stream(ScriptedLLM(_search_script()), "u:pills-search", "Cho xem báo cáo")
    rid, expected = _rid_and_pills(events)

    answers = [e for e in events if e["type"] == "answer"]
    assert len(answers) == 1
    assert answers[0]["pills"] == expected
    assert events[-1]["result"]["pills"] == expected


def test_turn_without_tools_has_empty_pills():
    events = _stream(
        ScriptedLLM(_answer_script()), "u:pills-empty", "Chào bạn, bạn làm được gì?"
    )

    answer = next(e for e in events if e["type"] == "answer")
    assert answer["pills"] == []
    assert events[-1]["result"]["pills"] == []


def test_pills_do_not_leak_to_next_turn():
    llm = ScriptedLLM(_search_script() + _answer_script())
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    first = list(svc.ask_stream(FakeClient(), "u:pills-leak", "Cho xem báo cáo"))
    assert first[-1]["result"]["pills"]

    second = list(svc.ask_stream(FakeClient(), "u:pills-leak", "Chào bạn, bạn làm được gì?"))
    assert second[-1]["result"]["pills"] == []


def test_ask_returns_pills():
    svc = Fivem1eService(llm=ScriptedLLM(_search_script()), checkpointer=MemorySaver())

    out = svc.ask(FakeClient(), "u:pills-ask", "Cho xem báo cáo")

    events = _stream(ScriptedLLM(_search_script()), "u:pills-ref", "Cho xem báo cáo")
    _, expected = _rid_and_pills(events)
    assert out["pills"] == expected
