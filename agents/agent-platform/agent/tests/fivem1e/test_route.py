import json

from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e.service import Fivem1eService
from fivem1e_fakes import FakeClient, ScriptedLLM


def _say(text: str) -> dict:
    return {"content": text, "tool_calls": []}


def _tool_messages(messages: list[dict]) -> list[dict]:
    return [m for m in messages if m.get("role") == "tool"]


INVENTED = "Tổng số báo cáo: 76. Phân bố theo hạng:\n\n- Hạng A: 12\n- Hạng B: 64"


def test_count_question_runs_tool_before_llm():
    llm = ScriptedLLM([_say(INVENTED)])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    out = svc.ask(FakeClient(), "u:route", "Đếm báo cáo theo hạng")

    assert len(llm.calls) == 1
    prompt = llm.calls[0]["messages"]
    assert [m["role"] for m in prompt] == ["system", "user", "assistant", "tool"]
    assert prompt[2] == {
        "role": "assistant", "content": "",
        "tool_calls": [{"id": "call_route_0_count_reports", "type": "function",
                        "function": {"name": "count_reports", "arguments": '{"group_by": "rank"}'}}],
    }
    assert prompt[3]["tool_call_id"] == "call_route_0_count_reports"
    assert prompt[3]["name"] == "count_reports"
    sent = json.loads(prompt[3]["content"])
    assert sent["total"] == 4
    assert sent["groups"] == [{"value": "A", "count": 2}, {"value": "B", "count": 2}]
    assert out["tool_calls"][0]["tool"] == "count_reports"
    assert out["tool_calls"][0]["result"]["groups"] == sent["groups"]


def test_count_question_stream_events_from_code_route():
    svc = Fivem1eService(llm=ScriptedLLM([_say("Có 2 báo cáo hạng A và 2 báo cáo hạng B.")]),
                         checkpointer=MemorySaver())

    events = list(svc.ask_stream(FakeClient(), "u:route-stream", "Đếm báo cáo theo hạng"))

    assert [e["type"] for e in events] == [
        "plan", "tool_start", "tool_end", "llm_wait", "answer", "done",
    ]
    assert events[1] == {"type": "tool_start", "tool": "count_reports", "args": {"group_by": "rank"}}
    assert set(events[2]) == {"type", "tool", "output"}
    assert events[2]["output"]["groups"] == [{"value": "A", "count": 2}, {"value": "B", "count": 2}]
    assert len([e for e in events if e["type"] == "answer"]) == 1
    assert events[-1]["result"]["steps"] == ["Đếm báo cáo theo nhóm"]


def test_tool_message_is_compact_but_executed_result_is_full():
    rows = FakeClient().rows * 5          # 20 reports
    llm = ScriptedLLM([_say("Có 10 báo cáo hạng A.")])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    events = list(svc.ask_stream(FakeClient(rows=rows), "u:compact", "Liệt kê báo cáo hạng A"))

    sent = json.loads(_tool_messages(llm.calls[0]["messages"])[0]["content"])
    assert sent["total"] == 10 and sent["returned"] == 10
    assert "description" not in sent["reports"][0]
    end = next(e for e in events if e["type"] == "tool_end")
    assert "description" in end["output"]["reports"][0]
    done = events[-1]["result"]
    assert "description" in done["tool_calls"][0]["result"]["reports"][0]
    assert done["pills"] == [
        f"Chi tiết báo cáo {end['output']['reports'][0]['report_id']}",
        f"Mốc thời gian báo cáo {end['output']['reports'][0]['report_id']}",
    ]


REPLAY = [
    ("Đếm báo cáo theo hạng", "count_reports", lambda r: r["groups"] == [
        {"value": "A", "count": 2}, {"value": "B", "count": 2}]),
    ("Liệt kê báo cáo hạng B", "list_reports", lambda r: r["total"] == 2),
    ("Tìm báo cáo về Hot press", "search_reports", lambda r: r["matched"] == 1),
    ("Báo cáo nào đang chờ bước 16?", "list_reports_by_step", lambda r: r["total"] == 1),
    ("Thống kê báo cáo theo bộ phận", "count_reports", lambda r: r["total"] == 4),
]


def test_five_turn_thread_with_tool_ignoring_llm_keeps_real_data():
    llm = ScriptedLLM([_say(INVENTED)])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    client = FakeClient()

    for turn, (question, tool, check) in enumerate(REPLAY):
        out = svc.ask(client, "u:replay", question)
        assert [c["tool"] for c in out["tool_calls"]] == [tool], question
        assert check(out["tool_calls"][0]["result"]), question
        prompt = llm.calls[-1]["messages"]
        assert prompt[-1]["role"] == "tool", question
        assert prompt[-3] == {"role": "user", "content": question}
        assert len(_tool_messages(prompt)) == 1, question   # earlier turns carry no tool messages
    assert len(llm.calls) == len(REPLAY)



class _BrokenClient(FakeClient):
    def load_reports(self, force: bool = False):
        self.loads += 1
        raise RuntimeError("backend down")


def test_routed_error_is_not_injected_and_guard_stays_active():
    llm = ScriptedLLM([_say("Tôi không biết."), _say("Tôi không biết.")])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    events = list(svc.ask_stream(_BrokenClient(), "u:route-err", "Đếm báo cáo theo hạng"))

    assert [m["role"] for m in llm.calls[0]["messages"]] == ["system", "user"]
    end = next(e for e in events if e["type"] == "tool_end")
    assert "error" in end["output"]
    assert events[-1]["result"]["tool_calls"] == []
    assert len(llm.calls) == 2          # tools_ran is False, so the guard nudged once


class _StopAfterFirstLoad(FakeClient):
    def __init__(self, svc, thread_id):
        super().__init__()
        self.svc, self.thread_id = svc, thread_id

    def load_reports(self, force: bool = False):
        out = super().load_reports(force)
        self.svc.stop(self.thread_id)
        return out


def test_stop_between_routed_calls_cancels_before_next_call():
    llm = ScriptedLLM([_say("Có 4 báo cáo.")])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    client = _StopAfterFirstLoad(svc, "u:route-stop")

    events = list(svc.ask_stream(client, "u:route-stop", "Đếm báo cáo theo hạng và DRBFM"))

    assert [e["type"] for e in events] == ["plan", "tool_start", "tool_end", "error"]
    assert events[-1]["code"] == "CANCELLED"
    assert client.loads == 1
    assert llm.calls == []
