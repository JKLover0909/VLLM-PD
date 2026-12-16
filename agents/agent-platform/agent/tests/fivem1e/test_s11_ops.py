import threading

import requests
from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e import service as service_mod
from domain.fivem1e.client import Fivem1eApiError
from domain.fivem1e.graph import nodes
from domain.fivem1e.service import Fivem1eService
from fivem1e_fakes import BlockingLLM, FakeClient, ScriptedLLM, tool_call


class BrokenLLM:
    def __init__(self, exc: Exception):
        self.exc = exc

    def chat(self, *args, **kwargs):
        raise self.exc


class RaisingClient(FakeClient):
    def load_reports(self, force: bool = False):
        raise Fivem1eApiError("5M1E HTTP 500: secret-backend-body")


def _last_error(svc, client=None, question="Xin chào"):
    events = list(svc.ask_stream(client or FakeClient(), "u:ops", question))
    assert events[-1]["type"] == "error"
    return events[-1]


def test_internal_error_hides_backend_text():
    svc = Fivem1eService(llm=BrokenLLM(RuntimeError("LLM HTTP 500: secret-llm-body")),
                         checkpointer=MemorySaver())
    err = _last_error(svc)
    assert err["code"] == "INTERNAL"
    assert err["message"] == service_mod.MSG_INTERNAL
    assert "secret" not in err["message"]


def test_llm_connection_error_maps_to_llm_down():
    svc = Fivem1eService(llm=BrokenLLM(requests.ConnectionError("refused 10.0.0.1:8998")),
                         checkpointer=MemorySaver())
    err = _last_error(svc)
    assert err["code"] == "LLM_DOWN"
    assert err["message"] == service_mod.MSG_LLM_DOWN


def test_api_error_message_is_generic():
    llm = ScriptedLLM([{"content": "", "tool_calls": [tool_call("search_reports", {"keyword": ""})]}])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    err = _last_error(svc, RaisingClient(), "Cho xem báo cáo")
    assert err["code"] == "API"
    assert err["message"] == service_mod.MSG_API


def test_error_paths_are_logged_with_detail(monkeypatch):
    rows = []
    monkeypatch.setattr(service_mod, "log", lambda event, **kw: rows.append((event, kw)))
    svc = Fivem1eService(llm=BrokenLLM(RuntimeError("LLM HTTP 500: secret-llm-body")),
                         checkpointer=MemorySaver())
    _last_error(svc)
    logged = [kw for event, kw in rows if event == "fivem1e.ask.error"]
    assert len(logged) == 1
    assert logged[0]["code"] == "INTERNAL"
    assert logged[0]["thread_id"] == "u:ops"
    assert "secret-llm-body" in logged[0]["error"]


def test_route_rejected_log_has_tool_names_only(monkeypatch):
    rows = []
    monkeypatch.setattr(nodes, "log", lambda event, **kw: rows.append((event, kw)))
    monkeypatch.setattr(
        nodes, "plan_tool_calls",
        lambda *a, **k: [{"tool": "search_reports", "args": {"keyword": "mat khau 1234"}}] * 2,
    )
    svc = Fivem1eService(llm=ScriptedLLM([{"content": "Đã tìm.", "tool_calls": []}]),
                         checkpointer=MemorySaver())
    svc.ask(FakeClient(), "u:redact", "Tìm mat khau 1234")
    rejected = [kw for event, kw in rows if event == "fivem1e.route.rejected"]
    assert rejected == [{"planned": ["search_reports"], "rejected": [["search_reports", "duplicate"]]}]
