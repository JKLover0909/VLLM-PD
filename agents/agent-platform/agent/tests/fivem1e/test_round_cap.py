import json

from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e.graph import nodes
from domain.fivem1e.service import Fivem1eService
from fivem1e_fakes import FakeClient, ScriptedLLM

REFUSAL = {"error": "TOO_MANY_CALLS", "message": (
    "Mỗi lượt tối đa 6 lệnh gọi tool, không gọi lại cùng tham số. "
    "Dùng count_reports với bộ lọc để đếm theo nhóm trong một lần gọi.")}
QUESTION = "phòng ban nào đang ôm nhiều hồ sơ chờ duyệt nhất"


def _call(call_id: str, name: str, args: dict) -> dict:
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


THIRTY = {"content": "", "tool_calls": [
    _call(f"call_s{n}", "list_reports", {"waiting_step": f"{n:02d}"}) for n in range(1, 31)]}
ANSWER = {"content": "Bộ phận Ép có nhiều báo cáo đang chờ nhất.", "tool_calls": []}


def test_cap_is_six():
    assert nodes.MAX_CALLS_PER_ROUND == 6


def test_thirty_list_calls_run_six_and_refuse_the_rest_with_tool_messages():
    llm = ScriptedLLM([THIRTY, ANSWER])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    out = svc.ask(FakeClient(), "u:cap30", QUESTION)

    assert [c["args"]["waiting_step"] for c in out["tool_calls"]] == ["01", "02", "03", "04", "05", "06"]
    tools = [m for m in llm.calls[1]["messages"] if m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in tools] == [f"call_s{n}" for n in range(1, 31)]
    assert all(json.loads(m["content"]) == REFUSAL for m in tools[6:])
    assert all("error" not in json.loads(m["content"]) for m in tools[:6])
    assert len(llm.calls) == 2


def test_refused_calls_emit_no_sse_and_are_not_executed():
    client = FakeClient()
    svc = Fivem1eService(llm=ScriptedLLM([THIRTY, ANSWER]), checkpointer=MemorySaver())

    events = list(svc.ask_stream(client, "u:cap-sse", QUESTION))

    assert len([e for e in events if e["type"] == "tool_start"]) == 6
    assert len([e for e in events if e["type"] == "tool_end"]) == 6
    assert client.loads == 6
    assert len(events[-1]["result"]["tool_calls"]) == 6


def test_duplicate_call_in_second_round_refused():
    first = {"content": "", "tool_calls": [_call("call_a", "list_reports", {"rank": "A"})]}
    again = {"content": "", "tool_calls": [_call("call_b", "list_reports", {"rank": "A"}),
                                           _call("call_c", "list_reports", {"rank": "B"})]}
    llm = ScriptedLLM([first, again, ANSWER])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    out = svc.ask(FakeClient(), "u:dup", QUESTION)

    assert [c["args"] for c in out["tool_calls"]] == [{"rank": "A"}, {"rank": "B"}]
    replies = [m for m in llm.calls[2]["messages"] if m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in replies] == ["call_a", "call_b", "call_c"]
    tools = {m["tool_call_id"]: json.loads(m["content"]) for m in replies}
    assert tools["call_b"] == REFUSAL
    assert tools["call_c"]["total"] == 2


class _FlakyClient(FakeClient):
    def load_reports(self, force: bool = False):
        self.loads += 1
        if self.loads == 1:
            raise RuntimeError("backend down")
        return self.rows, self.truncated


def test_failed_call_may_be_retried_with_same_args():
    first = {"content": "", "tool_calls": [_call("call_a", "list_reports", {"rank": "A"})]}
    retry = {"content": "", "tool_calls": [_call("call_b", "list_reports", {"rank": "A"})]}
    llm = ScriptedLLM([first, retry, ANSWER])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    out = svc.ask(_FlakyClient(), "u:retry", QUESTION)

    assert [c["result"].get("total") for c in out["tool_calls"]] == [None, 2]


def test_routed_group_filter_question_one_llm_call():
    llm = ScriptedLLM([ANSWER])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    out = svc.ask(FakeClient(), "u:ket", "Bộ phận nào đang có báo cáo bị kẹt")

    assert len(llm.calls) == 1
    prompt = llm.calls[0]["messages"]
    assert [m["role"] for m in prompt] == ["system", "user", "assistant", "tool"]
    assert prompt[2]["tool_calls"][0]["id"] == "call_route_0_count_reports"
    assert json.loads(prompt[2]["tool_calls"][0]["function"]["arguments"]) == {
        "group_by": "department", "waiting": True}
    sent = json.loads(prompt[3]["content"])
    assert sent["total"] == 3 and sent["population"] == 4
    assert "không xác định được báo cáo nào bị kẹt" in sent["note"]
    assert [c["tool"] for c in out["tool_calls"]] == ["count_reports"]


def test_routed_bad_args_result_is_dropped_like_other_errors(monkeypatch):
    llm = ScriptedLLM([ANSWER])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    monkeypatch.setattr(nodes, "plan_tool_calls",
                        lambda q, e, **k: [{"tool": "count_reports", "args": {"group_by": "colour"}}])

    svc.ask(FakeClient(), "u:bad", "Bộ phận nào có nhiều báo cáo nhất")

    assert [m["role"] for m in llm.calls[0]["messages"]] == ["system", "user"]


def test_planned_tool_outside_registry_is_not_run(monkeypatch):
    llm = ScriptedLLM([ANSWER])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    monkeypatch.setattr(nodes, "plan_tool_calls",
                        lambda q, e, **k: [{"tool": "delete_report", "args": {}},
                                           {"tool": "count_reports", "args": {"group_by": "rank"}}])

    out = svc.ask(FakeClient(), "u:allow", "Bộ phận nào có nhiều báo cáo nhất")

    assert [c["tool"] for c in out["tool_calls"]] == ["count_reports"]
    assert llm.calls[0]["messages"][2]["tool_calls"][0]["id"] == "call_route_0_count_reports"
