"""Parameterized tests for the unified domain proxy (MSM/5M1E/Abnormal).

Replaces tests/test_msm_agent.py, tests/test_fivem1e_agent.py and
tests/test_abnormal_agent.py: every shared behaviour is asserted once per
domain spec so the merge cannot silently drift one domain away from the
others. Capability-gated routes (actions/forms/lookup) are only expected
for domains whose ProxySpec declares the matching cap.
"""

import json

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from src.api import domain_proxy
from src.api.domain_proxy import (
    ABNORMAL,
    FIVEM1E,
    MSM,
    ProxyUnavailable,
    load_config,
    to_meibook_event,
)

PROXIES = [MSM, FIVEM1E, ABNORMAL]
PROXY_IDS = [proxy.spec.prefix for proxy in PROXIES]
CAPPED = [proxy for proxy in PROXIES if proxy.spec.caps]
CAPPED_IDS = [proxy.spec.prefix for proxy in CAPPED]

# Final review Minor #2 / Task 1 deferred follow-up #7: pin the expected caps
# per domain explicitly. Deriving expectations from ``proxy.spec.caps`` itself
# would let a caps addition to a read-only domain (e.g. "actions" on ABNORMAL)
# silently change the gating behaviour instead of failing the test.
EXPECTED_CAPS = {
    "msm": frozenset({"actions", "forms", "lookup"}),
    "fivem1e": frozenset(),
    "abnormal": frozenset(),
}


def _env(spec, base="http://agent"):
    prefix = spec.prefix.upper()
    return {
        f"{prefix}_AGENT_BASE": base,
        f"{prefix}_AGENT_USER": "u",
        f"{prefix}_AGENT_PASS": "p",
    }


def _client(proxy, handler, monkeypatch):
    cfg = load_config(proxy.spec, _env(proxy.spec))
    monkeypatch.setattr(proxy, "_config", cfg)
    monkeypatch.setattr(proxy, "_http", httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(proxy, "sessions", domain_proxy.Sessions())
    monkeypatch.setattr(proxy, "_verify_employee", lambda employee_id: None)
    app = FastAPI()
    app.include_router(proxy.router)
    return TestClient(app)


# --- config: fail closed, strip slash, hide password -----------------------


@pytest.mark.parametrize("proxy", PROXIES, ids=PROXY_IDS)
@pytest.mark.parametrize("missing", ["BASE", "USER", "PASS"])
def test_load_config_fails_closed_when_key_missing(proxy, missing):
    env = _env(proxy.spec)
    del env[f"{proxy.spec.prefix.upper()}_AGENT_{missing}"]
    with pytest.raises(ProxyUnavailable):
        load_config(proxy.spec, env)


@pytest.mark.parametrize("proxy", PROXIES, ids=PROXY_IDS)
def test_load_config_strips_slash_and_hides_password(proxy):
    env = _env(proxy.spec, base="http://192.168.10.171:8700/")
    env[f"{proxy.spec.prefix.upper()}_AGENT_PASS"] = "secret"
    cfg = load_config(proxy.spec, env)
    assert cfg.base_url == "http://192.168.10.171:8700"
    assert "secret" not in repr(cfg)


# --- token cache: one JWT, reuse, invalidate, 401 re-login ------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("proxy", PROXIES, ids=PROXY_IDS)
async def test_token_fetched_once_then_reused(proxy):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == domain_proxy.LOGIN_PATH:
            return httpx.Response(200, json={"token": "jwt-1"})
        return httpx.Response(200, json={"ok": True})

    cfg = load_config(proxy.spec, _env(proxy.spec))
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cache = domain_proxy.TokenCache(cfg, client, proxy.spec.title)
    await domain_proxy._send(cfg, client, cache, "/agent/v1/threads", {"title": proxy.spec.title})
    await domain_proxy._send(cfg, client, cache, "/agent/v1/threads", {"title": proxy.spec.title})
    assert calls.count(domain_proxy.LOGIN_PATH) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("proxy", PROXIES, ids=PROXY_IDS)
async def test_invalidate_forces_a_new_login(proxy):
    replies = [{"token": "jwt-1"}, {"token": "jwt-2"}]
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=replies[len(calls) - 1])

    cfg = load_config(proxy.spec, _env(proxy.spec))
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cache = domain_proxy.TokenCache(cfg, client, proxy.spec.title)
    assert await cache.token() == "jwt-1"
    cache.invalidate()
    assert await cache.token() == "jwt-2"


@pytest.mark.asyncio
@pytest.mark.parametrize("proxy", PROXIES, ids=PROXY_IDS)
async def test_post_relogin_once_on_401(proxy):
    logins = []
    apis = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == domain_proxy.LOGIN_PATH:
            logins.append(request)
            return httpx.Response(200, json={"token": f"jwt-{len(logins)}"})
        apis.append(request)
        return httpx.Response(401 if len(apis) == 1 else 200, json={"ok": True})

    cfg = load_config(proxy.spec, _env(proxy.spec))
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cache = domain_proxy.TokenCache(cfg, client, proxy.spec.title)
    response = await domain_proxy._post(cfg, client, cache, "/agent/v1/threads", {})
    assert response.status_code == 200
    assert len(logins) == 2


# --- SSE vocabulary mapping --------------------------------------------------


@pytest.mark.parametrize("proxy", PROXIES, ids=PROXY_IDS)
def test_to_meibook_event_maps_vocabulary(proxy):
    assert to_meibook_event({"type": "answer", "text": "x"}) == {"type": "token", "content": "x"}
    assert to_meibook_event({"type": "token", "content": "máy"}) == {"type": "token", "content": "máy"}
    result = {"answer": "ok", "pending": [{"action_id": "a1"}], "views": [{"kind": "table"}]}
    assert to_meibook_event({"type": "done", "result": result})["result"] == result
    assert to_meibook_event({"type": "plan"}) == {"type": "meta", "label": "Lập kế hoạch tra cứu"}
    assert to_meibook_event({"type": "plan", "label": "Đang lập kế hoạch"}) == {
        "type": "meta", "label": "Đang lập kế hoạch",
    }
    assert to_meibook_event({
        "type": "tool_start", "tool": "search_reports", "label": "Đang tra cứu báo cáo",
    }) == {"type": "meta", "label": "Đang tra cứu báo cáo"}
    assert to_meibook_event({"type": "tool_start", "tool": "search_machines"}) == {
        "type": "meta", "label": "Đang tra cứu: search_machines",
    }
    assert to_meibook_event({"type": "tool_start"}) == {"type": "meta", "label": "Đang xử lý dữ liệu"}
    assert to_meibook_event({"type": "tool_end"}) == {"type": "meta", "label": "Đã hoàn thành tra cứu"}
    assert to_meibook_event({"type": "tool_end", "label": "Đã tra cứu xong"}) == {
        "type": "meta", "label": "Đã tra cứu xong",
    }
    assert to_meibook_event({"type": "llm_wait", "step": "think"}) is None


# --- thread bindings: per-session reuse + LRU eviction ----------------------


@pytest.mark.parametrize("proxy", PROXIES, ids=PROXY_IDS)
def test_thread_binding_lru(proxy):
    sessions = domain_proxy.Sessions()
    for i in range(501):
        sessions.bind(f"s{i}", f"t{i}")
    assert sessions.thread("s0") is None  # oldest binding evicted first
    assert sessions.thread("s1") == "t1"
    assert sessions.thread("s500") == "t500"


# --- route gating: capability routes exist only when declared ---------------


@pytest.mark.parametrize("proxy", PROXIES, ids=PROXY_IDS)
def test_confirm_forms_lookup_routes_gated(proxy):
    assert proxy.spec.caps == EXPECTED_CAPS[proxy.spec.prefix]
    paths = {route.path for route in proxy.router.routes}
    base = f"/{proxy.spec.prefix}"
    assert f"{base}/query/stream" in paths
    assert f"{base}/query/stop" in paths
    capability_paths = [
        p for p in paths
        if p.startswith(f"{base}/actions/")
        or p.startswith(f"{base}/forms/")
        or p.startswith(f"{base}/lookup")
    ]
    if proxy.spec.caps:
        assert {
            f"{base}/actions/{{action_id}}/confirm",
            f"{base}/actions/{{action_id}}/cancel",
            f"{base}/forms/submit",
            f"{base}/lookup",
        } <= paths
    else:
        # No capability route may exist at all: Abnormal/5M1E upstream confirm
        # is fake, so Meibook must not even expose the endpoints.
        assert capability_paths == []
        app = FastAPI()
        app.include_router(proxy.router)
        client = TestClient(app)
        assert client.post(f"{base}/actions/x/confirm", json={"session_id": "s", "employee_id": "E"}).status_code == 404
        assert client.post(f"{base}/actions/x/cancel", json={"session_id": "s", "employee_id": "E"}).status_code == 404
        assert client.post(f"{base}/forms/submit", json={"session_id": "s", "employee_id": "E", "kind": "k"}).status_code == 404
        assert client.get(f"{base}/lookup?kind=users").status_code == 404


# --- stream behaviour over the router ---------------------------------------


@pytest.mark.parametrize("proxy", PROXIES, ids=PROXY_IDS)
def test_unconfigured_returns_503(proxy, monkeypatch):
    prefix = proxy.spec.prefix.upper()
    for name in ("BASE", "USER", "PASS"):
        monkeypatch.delenv(f"{prefix}_AGENT_{name}", raising=False)
    monkeypatch.setattr(proxy, "_config", None)
    monkeypatch.setattr(proxy, "_verify_employee", lambda employee_id: None)
    app = FastAPI()
    app.include_router(proxy.router)
    r = TestClient(app).post(f"/{proxy.spec.prefix}/query/stream", json={
        "session_id": "s1", "question": "hỏi", "employee_id": "E1",
    })
    assert r.status_code == 503
    assert r.json()["detail"] == proxy.spec.not_configured_code


@pytest.mark.parametrize("proxy", PROXIES, ids=PROXY_IDS)
def test_stream_happy_path(proxy, monkeypatch):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/agent/v1/threads":
            return httpx.Response(200, json={"thread_id": "u:conv-1"})
        if request.url.path.endswith("/messages/stream"):
            return httpx.Response(200, content=(
                b'data: {"type":"answer","text":"Co 3 may"}\n\n'
                b'data: {"type":"done","result":{"answer":"Co 3 may","pending":[]}}\n\n'
            ))
        return httpx.Response(200, json={"token": "jwt-1"})

    client = _client(proxy, handler, monkeypatch)
    with client.stream("POST", f"/{proxy.spec.prefix}/query/stream", json={
        "session_id": "s1", "question": "máy nào quá hạn", "employee_id": "E1",
    }) as r:
        body = b"".join(r.iter_bytes()).decode()

    assert '"type": "token"' in body
    assert '"content": "Co 3 may"' in body
    assert '"type": "done"' in body
    thread_requests = [req for req in seen if req.url.path == "/agent/v1/threads"]
    assert len(thread_requests) == 1
    assert json.loads(thread_requests[0].content) == {"title": proxy.spec.title}
    assert proxy.sessions.thread("s1") == "u:conv-1"


@pytest.mark.parametrize("proxy", PROXIES, ids=PROXY_IDS)
def test_stream_auth_error_code(proxy, monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/agent/v1/threads":
            return httpx.Response(200, json={"thread_id": "u:conv-1"})
        if request.url.path.endswith("/messages/stream"):
            return httpx.Response(401)
        return httpx.Response(200, json={"token": "jwt-1"})

    client = _client(proxy, handler, monkeypatch)
    with client.stream("POST", f"/{proxy.spec.prefix}/query/stream", json={
        "session_id": "s1", "question": "hỏi", "employee_id": "E1",
    }) as r:
        body = b"".join(r.iter_bytes()).decode()

    assert '"type": "error"' in body
    assert f'"code": "{proxy.spec.auth_code}"' in body


@pytest.mark.parametrize("proxy", PROXIES, ids=PROXY_IDS)
@pytest.mark.parametrize("status", [409, 503])
def test_stream_busy_status_maps_to_llm_busy(proxy, monkeypatch, status):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/agent/v1/threads":
            return httpx.Response(200, json={"thread_id": "u:conv-1"})
        if request.url.path.endswith("/messages/stream"):
            return httpx.Response(status)
        return httpx.Response(200, json={"token": "jwt-1"})

    client = _client(proxy, handler, monkeypatch)
    with client.stream("POST", f"/{proxy.spec.prefix}/query/stream", json={
        "session_id": "s1", "question": "hỏi", "employee_id": "E1",
    }) as r:
        body = b"".join(r.iter_bytes()).decode()

    assert '"type": "error"' in body
    assert '"code": "LLM_BUSY"' in body


@pytest.mark.parametrize("proxy", PROXIES, ids=PROXY_IDS)
def test_second_question_reuses_the_thread(proxy, monkeypatch):
    created = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/agent/v1/threads":
            created.append(1)
            return httpx.Response(200, json={"thread_id": "u:conv-1"})
        if request.url.path.endswith("/messages/stream"):
            return httpx.Response(200, content=b'data: {"type":"done","result":{}}\n\n')
        return httpx.Response(200, json={"token": "jwt-1"})

    client = _client(proxy, handler, monkeypatch)
    for _ in range(2):
        with client.stream("POST", f"/{proxy.spec.prefix}/query/stream", json={
            "session_id": "s1", "question": "hỏi lại", "employee_id": "E1",
        }) as r:
            b"".join(r.iter_bytes())
    assert len(created) == 1


@pytest.mark.parametrize("proxy", PROXIES, ids=PROXY_IDS)
def test_stop_forwards_to_upstream_thread_stop(proxy, monkeypatch):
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

    client = _client(proxy, handler, monkeypatch)
    with client.stream("POST", f"/{proxy.spec.prefix}/query/stream", json={
        "session_id": "s-stop", "question": "hỏi", "employee_id": "E1",
    }) as r:
        b"".join(r.iter_bytes())
    r = client.post(f"/{proxy.spec.prefix}/query/stop", json={"session_id": "s-stop", "employee_id": "E1"})
    assert r.status_code == 204
    assert "/agent/v1/threads/u:conv-1/stop" in seen


@pytest.mark.parametrize("proxy", PROXIES, ids=PROXY_IDS)
def test_stop_without_a_session_returns_204_without_calling_the_agent(proxy, monkeypatch):
    touched = []

    def handler(request: httpx.Request) -> httpx.Response:
        touched.append(request.url.path)
        return httpx.Response(200, json={"token": "jwt-1"})

    client = _client(proxy, handler, monkeypatch)
    r = client.post(f"/{proxy.spec.prefix}/query/stop", json={"session_id": "unknown", "employee_id": "E1"})
    assert r.status_code == 204
    assert touched == []


# --- employee verification gate ---------------------------------------------


@pytest.mark.parametrize("proxy", PROXIES, ids=PROXY_IDS)
def test_requests_are_rejected_when_no_employee_verifier_is_wired(proxy, monkeypatch):
    cfg = load_config(proxy.spec, _env(proxy.spec))
    monkeypatch.setattr(proxy, "_config", cfg)
    monkeypatch.setattr(proxy, "_verify_employee", None)
    app = FastAPI()
    app.include_router(proxy.router)
    r = TestClient(app).post(f"/{proxy.spec.prefix}/query/stream", json={
        "session_id": "s1", "question": "hỏi", "employee_id": "E1",
    })
    assert r.status_code == 503
    assert r.json()["detail"] == "EMPLOYEE_AUTH_NOT_WIRED"


@pytest.mark.parametrize("proxy", PROXIES, ids=PROXY_IDS)
def test_invalid_employee_is_rejected_before_the_agent_is_called(proxy, monkeypatch):
    touched = []

    def handler(request: httpx.Request) -> httpx.Response:
        touched.append(request.url.path)
        return httpx.Response(200, json={"token": "jwt-1"})

    def reject(employee_id):
        raise HTTPException(403, {"code": "INVALID_EMPLOYEE_ID"})

    client = _client(proxy, handler, monkeypatch)
    monkeypatch.setattr(proxy, "_verify_employee", reject)
    r = client.post(f"/{proxy.spec.prefix}/query/stream", json={
        "session_id": "s9", "question": "hỏi", "employee_id": "nobody",
    })
    assert r.status_code == 403
    assert touched == []


def test_module_set_employee_verifier_wires_every_proxy():
    before = {proxy.spec.prefix: proxy._verify_employee for proxy in PROXIES}
    try:
        sentinel = lambda employee_id: None
        domain_proxy.set_employee_verifier(sentinel)
        for proxy in PROXIES:
            assert proxy._verify_employee is sentinel
    finally:
        for proxy in PROXIES:
            proxy._verify_employee = before[proxy.spec.prefix]


# --- capability routes: actions / forms / lookup (MSM only today) -----------


@pytest.mark.parametrize("proxy", CAPPED, ids=CAPPED_IDS)
def test_confirm_without_a_thread_returns_404(proxy, monkeypatch):
    client = _client(proxy, lambda request: httpx.Response(200, json={"token": "x"}), monkeypatch)
    r = client.post(f"/{proxy.spec.prefix}/actions/abc/confirm", json={"session_id": "nope", "employee_id": "E1"})
    assert r.status_code == 404
    assert r.json()["detail"] == "SESSION_NOT_FOUND"


@pytest.mark.parametrize("proxy", CAPPED, ids=CAPPED_IDS)
def test_form_submit_forwards_to_agent_and_returns_pending(proxy, monkeypatch):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/agent/v1/threads":
            return httpx.Response(200, json={"thread_id": "u:conv-1"})
        if request.url.path == "/agent/v1/threads/u:conv-1/forms":
            seen.append(request)
            return httpx.Response(200, json={"pending": [{"action_id": "act-1", "summary": "Tao may"}]})
        return httpx.Response(200, json={"token": "jwt-1"})

    client = _client(proxy, handler, monkeypatch)
    r = client.post(f"/{proxy.spec.prefix}/forms/submit", json={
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


@pytest.mark.parametrize("proxy", CAPPED, ids=CAPPED_IDS)
def test_lookup_forwards_to_agent(proxy, monkeypatch):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/agent/v1/lookup":
            seen.append(request)
            return httpx.Response(200, json=[{"value": "u1", "label": "User 1"}])
        return httpx.Response(200, json={"token": "jwt-1"})

    client = _client(proxy, handler, monkeypatch)
    r = client.get(f"/{proxy.spec.prefix}/lookup?kind=users&q=test&employee_id=E1")
    assert r.status_code == 200
    assert r.json() == [{"value": "u1", "label": "User 1"}]
    assert len(seen) == 1
    assert seen[0].url.params["kind"] == "users"
    assert seen[0].url.params["q"] == "test"
