import httpx
import pytest
from fastapi.testclient import TestClient

from src.api import msm_agent
from src.api.msm_agent import (
    MsmAgentUnavailable,
    MsmTokenCache,
    load_config,
    to_meibook_event,
)


def test_load_config_fails_closed_when_a_key_is_missing():
    with pytest.raises(MsmAgentUnavailable):
        load_config({"MSM_AGENT_BASE": "http://x", "MSM_AGENT_USER": "u"})


def test_load_config_strips_trailing_slash():
    cfg = load_config({
        "MSM_AGENT_BASE": "http://192.168.10.171:8700/",
        "MSM_AGENT_USER": "agent-integration",
        "MSM_AGENT_PASS": "secret",
    })
    assert cfg.base_url == "http://192.168.10.171:8700"


@pytest.mark.asyncio
async def test_token_is_fetched_once_then_reused():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"token": "jwt-1"})

    cfg = load_config({
        "MSM_AGENT_BASE": "http://agent", "MSM_AGENT_USER": "u", "MSM_AGENT_PASS": "p",
    })
    cache = MsmTokenCache(cfg, httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    assert await cache.token() == "jwt-1"
    assert await cache.token() == "jwt-1"
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_invalidate_forces_a_new_login():
    replies = [{"token": "jwt-1"}, {"token": "jwt-2"}]
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=replies[len(calls) - 1])

    cfg = load_config({
        "MSM_AGENT_BASE": "http://agent", "MSM_AGENT_USER": "u", "MSM_AGENT_PASS": "p",
    })
    cache = MsmTokenCache(cfg, httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    assert await cache.token() == "jwt-1"
    cache.invalidate()
    assert await cache.token() == "jwt-2"


def test_answer_becomes_a_token_event():
    assert to_meibook_event({"type": "answer", "text": "Xin chào"}) == {
        "type": "token", "content": "Xin chào",
    }


def test_token_events_pass_through():
    assert to_meibook_event({"type": "token", "content": "máy"}) == {
        "type": "token", "content": "máy",
    }


def test_done_carries_pending_and_views_untouched():
    result = {"answer": "ok", "pending": [{"action_id": "a1"}], "views": [{"kind": "table"}]}
    assert to_meibook_event({"type": "done", "result": result})["result"] == result


def test_progress_events_become_meta():
    assert to_meibook_event({"type": "tool_start", "tool": "search_machines", "label": "Đang tra máy"}) == {
        "type": "meta", "label": "Đang tra máy",
    }


def test_plan_and_tool_events_without_labels_use_default_meta_labels():
    assert to_meibook_event({"type": "plan"}) == {"type": "meta", "label": "Lập kế hoạch tra cứu"}
    assert to_meibook_event({"type": "tool_start", "tool": "search_machines"}) == {
        "type": "meta", "label": "Đang tra cứu: search_machines",
    }
    assert to_meibook_event({"type": "tool_start"}) == {"type": "meta", "label": "Đang xử lý dữ liệu"}
    assert to_meibook_event({"type": "tool_end"}) == {"type": "meta", "label": "Đã hoàn thành tra cứu"}


def test_unknown_events_are_dropped():
    assert to_meibook_event({"type": "llm_wait", "step": "think"}) is None


def _client(handler, monkeypatch):
    cfg = msm_agent.load_config({
        "MSM_AGENT_BASE": "http://agent", "MSM_AGENT_USER": "u", "MSM_AGENT_PASS": "p",
    })
    monkeypatch.setattr(msm_agent, "_config", cfg)
    monkeypatch.setattr(msm_agent, "_http", httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    msm_agent.SESSIONS = msm_agent.MsmSessions()
    monkeypatch.setattr(msm_agent, "_verify_employee", lambda employee_id: None)
    from fastapi import FastAPI
    app = FastAPI()
    app.include_router(msm_agent.router)
    return TestClient(app)


def test_unconfigured_returns_503(monkeypatch):
    monkeypatch.setattr(msm_agent, "_verify_employee", lambda employee_id: None)
    monkeypatch.setattr(msm_agent, "_config", None)
    from fastapi import FastAPI
    app = FastAPI()
    app.include_router(msm_agent.router)
    r = TestClient(app).post("/msm/query/stream", json={
        "session_id": "s1", "question": "máy nào quá hạn", "employee_id": "E1",
    })
    assert r.status_code == 503


def test_first_question_creates_one_thread_and_streams_tokens(monkeypatch):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == "/agent/v1/threads":
            return httpx.Response(200, json={"thread_id": "u:conv-1"})
        if request.url.path.endswith("/messages/stream"):
            return httpx.Response(200, content=(
                b'data: {"type":"answer","text":"Co 3 may"}\n\n'
                b'data: {"type":"done","result":{"answer":"Co 3 may","pending":[]}}\n\n'
            ))
        return httpx.Response(200, json={"token": "jwt-1"})

    client = _client(handler, monkeypatch)
    with client.stream("POST", "/msm/query/stream", json={
        "session_id": "s1", "question": "máy nào quá hạn", "employee_id": "E1",
    }) as r:
        body = b"".join(r.iter_bytes()).decode()

    assert '"type": "token"' in body.replace('{"type":', '{"type":')
    assert '"content": "Co 3 may"' in body
    assert seen.count("/agent/v1/threads") == 1
    assert msm_agent.SESSIONS.thread("s1") == "u:conv-1"


def test_second_question_reuses_the_thread(monkeypatch):
    created = []

    def handler(request):
        if request.url.path == "/agent/v1/threads":
            created.append(1)
            return httpx.Response(200, json={"thread_id": "u:conv-1"})
        if request.url.path.endswith("/messages/stream"):
            return httpx.Response(200, content=b'data: {"type":"done","result":{}}\n\n')
        return httpx.Response(200, json={"token": "jwt-1"})

    client = _client(handler, monkeypatch)
    for _ in range(2):
        with client.stream("POST", "/msm/query/stream", json={
            "session_id": "s1", "question": "hỏi lại", "employee_id": "E1",
        }) as r:
            b"".join(r.iter_bytes())
    assert len(created) == 1


def test_stop_forwards_to_upstream_thread_stop(monkeypatch):
    seen = []

    def handler(request):
        seen.append(request.url.path)
        if request.url.path == "/agent/v1/threads":
            return httpx.Response(200, json={"thread_id": "u:conv-1"})
        if request.url.path.endswith("/messages/stream"):
            return httpx.Response(200, content=b'data: {"type":"done","result":{}}\n\n')
        if request.url.path.endswith("/stop"):
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(200, json={"token": "jwt-1"})

    client = _client(handler, monkeypatch)
    with client.stream("POST", "/msm/query/stream", json={
        "session_id": "s-stop", "question": "hỏi", "employee_id": "E1",
    }) as r:
        b"".join(r.iter_bytes())
    r = client.post("/msm/query/stop", json={"session_id": "s-stop", "employee_id": "E1"})
    assert r.status_code == 204
    assert "/agent/v1/threads/u:conv-1/stop" in seen


def test_stop_without_a_session_returns_204(monkeypatch):
    client = _client(lambda request: httpx.Response(200, json={"token": "x"}), monkeypatch)
    r = client.post("/msm/query/stop", json={"session_id": "nope", "employee_id": "E1"})
    assert r.status_code == 204


def test_confirm_without_a_thread_returns_404(monkeypatch):
    client = _client(lambda request: httpx.Response(200, json={"token": "x"}), monkeypatch)
    r = client.post("/msm/actions/abc/confirm", json={"session_id": "nope", "employee_id": "E1"})
    assert r.status_code == 404


def test_requests_are_rejected_when_no_employee_verifier_is_wired(monkeypatch):
    cfg = msm_agent.load_config({
        "MSM_AGENT_BASE": "http://agent", "MSM_AGENT_USER": "u", "MSM_AGENT_PASS": "p",
    })
    monkeypatch.setattr(msm_agent, "_config", cfg)
    monkeypatch.setattr(msm_agent, "_verify_employee", None)
    from fastapi import FastAPI
    app = FastAPI()
    app.include_router(msm_agent.router)
    r = TestClient(app).post("/msm/query/stream", json={
        "session_id": "s1", "question": "hỏi", "employee_id": "E1",
    })
    assert r.status_code == 503
    assert r.json()["detail"] == "EMPLOYEE_AUTH_NOT_WIRED"


def test_invalid_employee_is_rejected_before_the_agent_is_called(monkeypatch):
    touched = []

    def handler(request):
        touched.append(request.url.path)
        return httpx.Response(200, json={"token": "jwt-1"})

    def reject(employee_id):
        from fastapi import HTTPException
        raise HTTPException(403, {"code": "INVALID_EMPLOYEE_ID"})

    client = _client(handler, monkeypatch)
    monkeypatch.setattr(msm_agent, "_verify_employee", reject)
    r = client.post("/msm/query/stream", json={
        "session_id": "s9", "question": "hỏi", "employee_id": "nobody",
    })
    assert r.status_code == 403
    assert touched == []


def test_form_submit_forwards_to_agent_and_returns_pending(monkeypatch):
    import json
    seen = []

    def handler(request):
        if request.url.path == "/agent/v1/threads":
            return httpx.Response(200, json={"thread_id": "u:conv-1"})
        if request.url.path == "/agent/v1/threads/u:conv-1/forms":
            seen.append(request)
            return httpx.Response(200, json={"pending": [{"action_id": "act-1", "summary": "Tao may"}]})
        return httpx.Response(200, json={"token": "jwt-1"})

    client = _client(handler, monkeypatch)
    r = client.post("/msm/forms/submit", json={
        "session_id": "s-form",
        "employee_id": "E1",
        "kind": "create_machine",
        "values": {"machine_id": "M01", "machine_name": "May 1"},
    })
    assert r.status_code == 200
    assert r.json() == {"pending": [{"action_id": "act-1", "summary": "Tao may"}]}
    assert len(seen) == 1
    assert json.loads(seen[0].content) == {
        "kind": "create_machine",
        "values": {"machine_id": "M01", "machine_name": "May 1"},
        "action_id": None,
    }


def test_lookup_forwards_to_agent(monkeypatch):
    seen = []

    def handler(request):
        if request.url.path == "/agent/v1/lookup":
            seen.append(request)
            return httpx.Response(200, json=[{"value": "u1", "label": "User 1"}])
        return httpx.Response(200, json={"token": "jwt-1"})

    client = _client(handler, monkeypatch)
    r = client.get("/msm/lookup?kind=users&q=test&employee_id=E1")
    assert r.status_code == 200
    assert r.json() == [{"value": "u1", "label": "User 1"}]
    assert len(seen) == 1
    assert seen[0].url.params["kind"] == "users"
    assert seen[0].url.params["q"] == "test"

