from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e import guards
from domain.fivem1e.client import Fivem1eApiError, Fivem1eAuthError
from domain.fivem1e.service import Fivem1eService
from fivem1e_fakes import FakeClient, ScriptedLLM, tool_call


class RaisingClient(FakeClient):
    def __init__(self, exc: Exception):
        super().__init__()
        self.exc = exc

    def load_reports(self, force: bool = False):
        raise self.exc


def _tool_then_answer() -> list[dict]:
    return [
        {"content": "", "tool_calls": [tool_call("search_reports", {"keyword": ""})]},
        {"content": "Có 4 báo cáo.", "tool_calls": []},
    ]


def _run(exc: Exception, question: str = "Cho xem báo cáo"):
    llm = ScriptedLLM(_tool_then_answer())
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    events = list(svc.ask_stream(RaisingClient(exc), "u:err", question))
    return svc, llm, events


def test_auth_error_in_tool_ends_turn_with_one_auth_error():
    svc, _, events = _run(Fivem1eAuthError("Phiên đăng nhập 5M1E đã hết hạn; vui lòng đăng nhập lại"))
    errors = [e for e in events if e["type"] == "error"]
    assert [e["code"] for e in errors] == ["AUTH"]
    assert errors[0] is events[-1]
    assert not [e for e in events if e["type"] in ("answer", "done")]
    assert not svc._transcript.has_rows("u:err")


def test_api_error_in_tool_ends_turn_with_api_error():
    svc, _, events = _run(Fivem1eApiError("5M1E HTTP 500: lỗi"))
    assert [e["code"] for e in events if e["type"] == "error"] == ["API"]
    assert not [e for e in events if e["type"] in ("answer", "done")]
    assert not svc._transcript.has_rows("u:err")


def test_failed_tool_gets_tool_end_before_error():
    _, _, events = _run(Fivem1eAuthError("hết hạn"))
    assert [e["type"] for e in events][-3:] == ["tool_start", "tool_end", "error"]
    assert events[-2]["output"] == {"error": "AUTH"}


def test_routed_tool_auth_error_ends_turn_before_any_llm_call():
    _, llm, events = _run(Fivem1eAuthError("hết hạn"), question="Đếm báo cáo theo hạng")
    assert [e["code"] for e in events if e["type"] == "error"] == ["AUTH"]
    assert llm.calls == []


def test_all_error_turn_is_not_grounded():
    llm = ScriptedLLM([
        {"content": "", "tool_calls": [tool_call("no_such_tool", {})]},
        {"content": "Có 5 báo cáo mới.", "tool_calls": []},
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    svc.ask(FakeClient(), "u:allerr", "Còn gì mới không?")
    assert len(llm.calls) >= 3
    assert llm.calls[2]["messages"][-1] == {"role": "user", "content": guards.nudge_text()}


def test_relayed_tool_errors_count_as_grounded():
    for call in (
        tool_call("count_reports", {"group_by": "rank", "waiting_step": "16", "waiting": False}),
        tool_call("list_reports", {"department": "Khoan laser"}),
    ):
        llm = ScriptedLLM([
            {"content": "", "tool_calls": [call]},
            {"content": "Bộ lọc chưa hợp lệ, bạn muốn bộ phận nào?", "tool_calls": []},
        ])
        svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
        out = svc.ask(FakeClient(), "u:relay", "Tra cứu báo cáo bộ phận Khoan laser")
        assert out["answer"] == "Bộ lọc chưa hợp lệ, bạn muốn bộ phận nào?"
        assert len(llm.calls) == 2
