import json

import httpx
import pytest
from fastapi.testclient import TestClient

from src.api import abnormal_agent
from src.api.abnormal_agent import (
    AbnormalAgentUnavailable,
    AbnormalTokenCache,
    load_config,
    to_meibook_event,
)


def test_load_config_fails_closed_when_a_key_is_missing():
    with pytest.raises(AbnormalAgentUnavailable):
        load_config({"ABNORMAL_AGENT_BASE": "http://x", "ABNORMAL_AGENT_USER": "u"})


def test_load_config_strips_trailing_slash_and_hides_password():
    cfg = load_config({
        "ABNORMAL_AGENT_BASE": "http://192.168.10.171:8701/",
        "ABNORMAL_AGENT_USER": "agent-integration",
        "ABNORMAL_AGENT_PASS": "secret",
    })
    assert cfg.base_url == "http://192.168.10.171:8701"
    assert "secret" not in repr(cfg)


@pytest.mark.asyncio
async def test_token_is_fetched_once_then_reused():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"token": "jwt-abnormal"})

    cfg = load_config({
        "ABNORMAL_AGENT_BASE": "http://agent", "ABNORMAL_AGENT_USER": "u", "ABNORMAL_AGENT_PASS": "p",
    })
    cache = AbnormalTokenCache(cfg, httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    assert await cache.token() == "jwt-abnormal"
    assert await cache.token() == "jwt-abnormal"
    assert len(calls) == 1


def test_to_meibook_event():
    assert to_meibook_event({"type": "answer", "text": "hello"}) == {"type": "token", "content": "hello"}
    assert to_meibook_event({"type": "token", "content": "world"}) == {"type": "token", "content": "world"}
    assert to_meibook_event({"type": "plan"}) == {"type": "meta", "label": "Lập kế hoạch tra cứu"}
    assert to_meibook_event({"type": "tool_start", "tool": "list_reports"}) == {"type": "meta", "label": "Đang tra cứu: list_reports"}
    assert to_meibook_event({"type": "tool_start"}) == {"type": "meta", "label": "Đang xử lý dữ liệu"}
    assert to_meibook_event({"type": "tool_end"}) == {"type": "meta", "label": "Đã hoàn thành tra cứu"}
    assert to_meibook_event({"type": "done", "result": {"k": "v"}}) == {"type": "done", "result": {"k": "v"}}


def test_progress_event_labels_pass_through():
    assert to_meibook_event({"type": "plan", "label": "Đang lập kế hoạch"}) == {
        "type": "meta", "label": "Đang lập kế hoạch",
    }
    assert to_meibook_event({
        "type": "tool_start", "tool": "list_reports", "label": "Đang đọc báo cáo",
    }) == {"type": "meta", "label": "Đang đọc báo cáo"}
    assert to_meibook_event({"type": "tool_end", "label": "Đã đọc xong"}) == {
        "type": "meta", "label": "Đã đọc xong",
    }


def _client(handler, monkeypatch):
    cfg = abnormal_agent.load_config({
        "ABNORMAL_AGENT_BASE": "http://agent", "ABNORMAL_AGENT_USER": "u", "ABNORMAL_AGENT_PASS": "p",
    })
    monkeypatch.setattr(abnormal_agent, "_config", cfg)
    monkeypatch.setattr(abnormal_agent, "_http", httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    abnormal_agent.SESSIONS = abnormal_agent.AbnormalSessions()
    monkeypatch.setattr(abnormal_agent, "_verify_employee", lambda employee_id: None)
    from fastapi import FastAPI
    app = FastAPI()
    app.include_router(abnormal_agent.router)
    return TestClient(app)


def test_unconfigured_returns_503(monkeypatch):
    monkeypatch.setattr(abnormal_agent, "_verify_employee", lambda employee_id: None)
    monkeypatch.setattr(abnormal_agent, "_config", None)
    from fastapi import FastAPI
    app = FastAPI()
    app.include_router(abnormal_agent.router)
    r = TestClient(app).post("/abnormal/query/stream", json={
        "session_id": "s1", "question": "báo cáo mới nhất", "employee_id": "E1",
    })
    assert r.status_code == 503


def test_first_question_creates_one_thread_titled_abnormal_and_streams(monkeypatch):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/agent/v1/threads":
            return httpx.Response(200, json={"thread_id": "u:conv-9"})
        if request.url.path.endswith("/messages/stream"):
            return httpx.Response(200, content=(
                b'data: {"type":"answer","text":"3 phieu moi"}\n\n'
                b'data: {"type":"done","result":{"answer":"3 phieu moi","pills":[]}}\n\n'
            ))
        return httpx.Response(200, json={"token": "jwt-1"})

    client = _client(handler, monkeypatch)
    with client.stream("POST", "/abnormal/query/stream", json={
        "session_id": "s1", "question": "báo cáo bất thường mới nhất", "employee_id": "E1",
    }) as r:
        body = b"".join(r.iter_bytes()).decode()

    assert '"content": "3 phieu moi"' in body
    thread_requests = [req for req in seen if req.url.path == "/agent/v1/threads"]
    assert len(thread_requests) == 1
    assert json.loads(thread_requests[0].content) == {"title": "Abnormal"}
    assert abnormal_agent.SESSIONS.thread("s1") == "u:conv-9"


def test_stop_forwards_to_upstream_thread_stop(monkeypatch):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == "/agent/v1/threads":
            return httpx.Response(200, json={"thread_id": "u:conv-1"})
        if request.url.path.endswith("/messages/stream"):
            return httpx.Response(200, content=b'data: {"type":"done","result":{}}\n\n')
        if request.url.path.endswith("/stop"):
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(200, json={"token": "jwt-1"})

    client = _client(handler, monkeypatch)
    with client.stream("POST", "/abnormal/query/stream", json={
        "session_id": "s-stop", "question": "hỏi", "employee_id": "E1",
    }) as r:
        b"".join(r.iter_bytes())
    r = client.post("/abnormal/query/stop", json={"session_id": "s-stop", "employee_id": "E1"})
    assert r.status_code == 204
    assert "/agent/v1/threads/u:conv-1/stop" in seen


def test_stop_without_a_session_returns_204_without_calling_the_agent(monkeypatch):
    touched = []

    def handler(request: httpx.Request) -> httpx.Response:
        touched.append(request.url.path)
        return httpx.Response(200, json={"token": "jwt-1"})

    client = _client(handler, monkeypatch)
    r = client.post("/abnormal/query/stop", json={"session_id": "unknown", "employee_id": "E1"})
    assert r.status_code == 204
    assert touched == []


def test_requests_are_rejected_when_no_employee_verifier_is_wired(monkeypatch):
    cfg = abnormal_agent.load_config({
        "ABNORMAL_AGENT_BASE": "http://agent", "ABNORMAL_AGENT_USER": "u", "ABNORMAL_AGENT_PASS": "p",
    })
    monkeypatch.setattr(abnormal_agent, "_config", cfg)
    monkeypatch.setattr(abnormal_agent, "_verify_employee", None)
    from fastapi import FastAPI
    app = FastAPI()
    app.include_router(abnormal_agent.router)
    r = TestClient(app).post("/abnormal/query/stream", json={
        "session_id": "s1", "question": "hỏi", "employee_id": "E1",
    })
    assert r.status_code == 503
    assert r.json()["detail"] == "EMPLOYEE_AUTH_NOT_WIRED"
