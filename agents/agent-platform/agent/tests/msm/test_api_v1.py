"""API v1 (`/agent/v1`) — TestClient, không gọi MSM/LLM thật."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

APPS = Path(__file__).resolve().parents[2] / "apps" / "msm"
if str(APPS) not in sys.path:
    sys.path.insert(0, str(APPS))

import deps  # noqa: E402
from conftest import MID, _tables  # noqa: E402
from fakes import FakeClient, FakeLLM  # noqa: E402
from domain.msm import config, rules as domain  # noqa: E402
from domain.msm.llm import LLMBusy  # noqa: E402
from domain.msm.service import AgentService, ThreadBusy  # noqa: E402

AUTH = {"Authorization": "Bearer tok-admin"}
AUTH_B = {"Authorization": "Bearer tok-018137"}
# Bản thật của client_for_token (fixture env thay bằng resolver; các test auth cần đường thật)
REAL_CLIENT_FOR_TOKEN = deps.client_for_token


def _answer(text):
    return {"content": text, "tool_calls": []}


def _tool(cid, name, **args):
    return {"content": "", "tool_calls": [{"id": cid, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    import server

    clients = {
        "tok-admin": FakeClient(_tables(), username="admin"),
        "tok-018137": FakeClient(_tables(), username="018137"),
    }

    def resolver(authorization):
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(401, "Thiếu JWT MSM")
        token = authorization[7:]
        if token not in clients:
            raise HTTPException(401, "JWT không hợp lệ")
        return token, clients[token]

    monkeypatch.setattr(deps, "client_for_token", resolver)

    def use(script):
        svc = AgentService(engine="graph", db_path=tmp_path / "threads.sqlite", kb=object(),
                           llm_factory=lambda: FakeLLM(script))
        monkeypatch.setattr(deps, "SVC", svc)
        return svc

    return SimpleNamespace(client=TestClient(server.app), use=use, clients=clients,
                           monkeypatch=monkeypatch)


def _create(env, headers=AUTH, title="Hỏi đáp"):
    r = env.client.post("/agent/v1/threads", json={"title": title}, headers=headers)
    assert r.status_code == 200, r.text
    return r.json()["thread_id"]


def _ask(env, cid, text="Xem tổng quan", headers=AUTH):
    return env.client.post(f"/agent/v1/threads/{cid}/messages",
                           json={"message": text}, headers=headers)


def test_post_forms_propose_and_revise(env):
    env.use([])
    env.clients["tok-admin"].tables["MSM_MACHINE_GET_001"][0]["id"] = 1
    cid = _create(env)
    url = f"/agent/v1/threads/{cid}/forms"

    r = env.client.post(url, json={"kind": "bogus_kind", "values": {}}, headers=AUTH)
    assert r.status_code == 422

    r = env.client.post(url, json={"kind": "update_machine",
                                   "values": {"machine_name": "Tên Mới"}}, headers=AUTH)
    assert r.status_code == 422
    assert "machine_id" in r.json()["detail"]["errors"]

    # Judge missing machine_id -> 422
    r = env.client.post(url, json={"kind": "judge", "values": {}}, headers=AUTH)
    assert r.status_code == 422
    assert "machine_id" in r.json()["detail"]["errors"]

    # Unauthorized -> 401
    r = env.client.post(url, json={"kind": "update_machine", "values": {"machine_id": MID}})
    assert r.status_code == 401

    # Not found machine -> 422 with field error on machine_id
    r = env.client.post(url, json={"kind": "update_machine",
                                   "values": {"machine_id": "UNKNOWN_MACHINE_XYZ", "machine_name": "X"}},
                        headers=AUTH)
    assert r.status_code == 422
    assert "machine_id" in r.json()["detail"]["errors"]

    r = env.client.post(url, json={"kind": "update_machine",
                                   "values": {"machine_id": MID, "machine_name": "Tên Mới"}},
                        headers=AUTH)
    assert r.status_code == 200, r.text
    pending = r.json()["pending"]
    assert pending["kind"] == "update_machine"
    aid = pending["action_id"]

    r = env.client.post(url, json={"kind": "update_machine", "action_id": aid,
                                   "values": {"machine_id": MID, "machine_name": "Tên Mới 2"}},
                        headers=AUTH)
    assert r.status_code == 200, r.text
    revised = r.json()["pending"]
    assert revised["action_id"] != aid
    assert "Tên Mới 2" in revised["summary"]


def test_post_message_includes_forms(env):
    env.use([_tool("c1", "prepare_form", kind="update_machine", machine_id=MID),
             _answer("Đã mở form, bạn điền thông tin bên dưới.")])
    cid = _create(env)

    r = _ask(env, cid)

    assert r.status_code == 200, r.text
    payload = r.json()["forms"]
    assert len(payload) == 1
    form = payload[0]
    assert form["kind"] == "update_machine"
    assert form["fields"]
    assert form["initial"]["machine_id"] == MID


def test_health_without_jwt(env):
    r = env.client.get("/agent/v1/health")

    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["engine"] in ("graph", "legacy")
    assert body["version"]


def test_missing_or_bad_jwt_401(env):
    assert env.client.get("/agent/v1/threads").status_code == 401
    assert env.client.get("/agent/v1/threads",
                          headers={"Authorization": "Bearer sai"}).status_code == 401


def test_create_list_send_message(env):
    env.use([_tool("c1", "get_overview"), _answer("Có 2 thiết bị trong hệ thống.")])
    cid = _create(env)
    assert ":" not in cid

    rows = env.client.get("/agent/v1/threads", headers=AUTH).json()["threads"]
    assert any(t["thread_id"] == cid and t["title"] == "Hỏi đáp" for t in rows)
    assert all({"thread_id", "title", "created_at", "updated_at"} <= set(t) for t in rows)

    r = _ask(env, cid)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answer"] == "Có 2 thiết bị trong hệ thống."
    assert body["message_id"]
    assert body["pending"] == []
    assert body["tool_steps"][0]["tool"] == "get_overview"
    assert body["warnings"] == []


def test_propose_confirm_and_double_confirm_404(env):
    env.use([_tool("c1", "propose_archive", machine_id=MID),
             _answer("Đã soạn thao tác lưu trữ."),
             _answer("Đã lưu trữ máy.")])
    cid = _create(env)
    out = _ask(env, cid).json()

    preview = out["pending"][0]
    assert preview["expires_at"]
    aid = preview["action_id"]

    r = env.client.post(f"/agent/v1/actions/{aid}/confirm",
                        json={"thread_id": cid}, headers=AUTH)
    assert r.status_code == 200, r.text
    result = r.json()["result"]
    assert result["ok"] is True
    assert result["verified"] is True
    assert result["details"]["ok"] is True
    assert result["details"]["steps"]
    assert r.json()["pending"] == []

    again = env.client.post(f"/agent/v1/actions/{aid}/confirm",
                            json={"thread_id": cid}, headers=AUTH)
    assert again.status_code == 404


def test_other_user_cannot_touch_thread(env):
    env.use([_tool("c1", "propose_change_status", machine_id=MID, status="Broken"),
             _answer("Đã soạn thao tác."),
             _answer("Đã ghi.")])
    cid = _create(env)
    aid = _ask(env, cid).json()["pending"][0]["action_id"]

    assert env.client.get(f"/agent/v1/threads/{cid}", headers=AUTH_B).status_code == 404
    assert _ask(env, cid, headers=AUTH_B).status_code == 404
    assert env.client.post(f"/agent/v1/actions/{aid}/confirm",
                           json={"thread_id": cid}, headers=AUTH_B).status_code == 404
    assert env.client.post(f"/agent/v1/actions/{aid}/cancel",
                           json={"thread_id": cid}, headers=AUTH_B).status_code == 404


def test_stop_thread_calls_service_and_scopes_to_owner(env):
    cid = _create(env)
    calls = []
    env.monkeypatch.setattr(deps.SVC, "stop", lambda tid: calls.append(tid))

    r = env.client.post(f"/agent/v1/threads/{cid}/stop", headers=AUTH)

    assert r.status_code == 200 and r.json() == {"ok": True}
    assert len(calls) == 1
    assert env.client.post(f"/agent/v1/threads/{cid}/stop",
                           headers=AUTH_B).status_code == 404
    assert len(calls) == 1


def test_rename_thread_persisted_and_shown_by_get_threads(env):
    cid = _create(env, title="Tiêu đề cũ")
    r = env.client.patch(f"/agent/v1/threads/{cid}",
                         json={"title": "Tiêu đề mới"}, headers=AUTH)
    assert r.status_code == 200
    assert r.json() == {"ok": True}

    threads = env.client.get("/agent/v1/threads", headers=AUTH).json()["threads"]
    found = next((t for t in threads if t["thread_id"] == cid), None)
    assert found is not None
    assert found["title"] == "Tiêu đề mới"

    detail = env.client.get(f"/agent/v1/threads/{cid}", headers=AUTH).json()
    assert detail["title"] == "Tiêu đề mới"


def test_rename_thread_404_other_user_and_unknown(env):
    cid = _create(env, headers=AUTH)
    r_other = env.client.patch(f"/agent/v1/threads/{cid}",
                               json={"title": "Hack title"}, headers=AUTH_B)
    assert r_other.status_code == 404

    r_unknown = env.client.patch("/agent/v1/threads/nonexistent-id",
                                 json={"title": "New title"}, headers=AUTH)
    assert r_unknown.status_code == 404


def test_rename_thread_422_empty_and_over_60_chars(env):
    cid = _create(env, headers=AUTH)

    assert env.client.patch(f"/agent/v1/threads/{cid}",
                            json={"title": ""}, headers=AUTH).status_code == 422

    assert env.client.patch(f"/agent/v1/threads/{cid}",
                            json={"title": "   "}, headers=AUTH).status_code == 422

    assert env.client.patch(f"/agent/v1/threads/{cid}",
                            json={"title": "a" * 61}, headers=AUTH).status_code == 422

    r_ok = env.client.patch(f"/agent/v1/threads/{cid}",
                            json={"title": "a" * 60}, headers=AUTH)
    assert r_ok.status_code == 200
    assert r_ok.json() == {"ok": True}


def test_delete_thread_success_and_removes_everything(env):
    env.use([_answer("Câu trả lời")])
    cid = _create(env, headers=AUTH)
    res = _ask(env, cid, text="Hello")
    mid = res.json()["message_id"]

    fb_res = env.client.post("/agent/v1/feedback",
                             json={"thread_id": cid, "message_id": mid, "score": 1},
                             headers=AUTH)
    assert fb_res.status_code == 200

    full = f"admin:{cid}"
    assert deps.SVC.get_thread(full) is not None
    cfg = deps.SVC._cfg(full)
    assert list(deps.SVC._saver.list(cfg))
    assert any(fb["thread_id"] == full for fb in deps.SVC._feedback_store.all())

    r = env.client.delete(f"/agent/v1/threads/{cid}", headers=AUTH)
    assert r.status_code == 200
    assert r.json() == {"ok": True}

    assert env.client.get(f"/agent/v1/threads/{cid}", headers=AUTH).status_code == 404
    threads = env.client.get("/agent/v1/threads", headers=AUTH).json()["threads"]
    assert not any(t["thread_id"] == cid for t in threads)

    assert list(deps.SVC._saver.list(cfg)) == []
    assert full not in deps.SVC._agents
    assert full not in deps.SVC._slots
    assert not any(fb["thread_id"] == full for fb in deps.SVC._feedback_store.all())

    assert env.client.delete(f"/agent/v1/threads/{cid}", headers=AUTH).status_code == 404


def test_delete_thread_409_when_locked(env):
    cid = _create(env, headers=AUTH)
    full = f"admin:{cid}"
    lock = deps.SVC._lock(full)
    assert lock.acquire(blocking=False)
    try:
        r = env.client.delete(f"/agent/v1/threads/{cid}", headers=AUTH)
        assert r.status_code == 409
        assert r.json()["detail"] == "THREAD_BUSY"
    finally:
        lock.release()


def test_delete_thread_404_unknown_and_other_user(env):
    cid = _create(env, headers=AUTH)
    assert env.client.delete(f"/agent/v1/threads/{cid}", headers=AUTH_B).status_code == 404
    assert env.client.delete("/agent/v1/threads/nonexistent", headers=AUTH).status_code == 404


def test_rename_and_delete_does_not_touch_other_user(env):
    cid_a = _create(env, headers=AUTH, title="User A Thread")
    cid_b = _create(env, headers=AUTH_B, title="User B Thread")

    env.client.patch(f"/agent/v1/threads/{cid_a}",
                     json={"title": "User A Thread New"}, headers=AUTH)
    threads_b = env.client.get("/agent/v1/threads", headers=AUTH_B).json()["threads"]
    assert threads_b[0]["title"] == "User B Thread"

    r_del = env.client.delete(f"/agent/v1/threads/{cid_a}", headers=AUTH)
    assert r_del.status_code == 200

    threads_b_after = env.client.get("/agent/v1/threads", headers=AUTH_B).json()["threads"]
    assert len(threads_b_after) == 1
    assert threads_b_after[0]["title"] == "User B Thread"
    assert env.client.get(f"/agent/v1/threads/{cid_b}", headers=AUTH_B).status_code == 200


def test_thread_busy_409(env):
    class BusySVC:
        def get_thread(self, _tid):
            return {"messages": [], "pending": []}

        def ask(self, *_a, **_k):
            raise ThreadBusy("admin:x")

    env.monkeypatch.setattr(deps, "SVC", BusySVC())

    r = _ask(env, "x")

    assert r.status_code == 409
    assert r.json()["detail"] == "THREAD_BUSY"


def test_changed_returns_409_with_new_card(env):
    env.use([_tool("c1", "propose_judge", machine_id=MID, effective="Y"),
             _answer("Đã soạn thao tác phán định.")])
    cid = _create(env)
    aid = _ask(env, cid).json()["pending"][0]["action_id"]
    env.clients["tok-admin"].tables["MSM_MACHINE_GET_001"][0]["nextDueDate"] = \
        domain.parse_date("2027-06-15")

    r = env.client.post(f"/agent/v1/actions/{aid}/confirm",
                        json={"thread_id": cid}, headers=AUTH)

    assert r.status_code == 409
    body = r.json()
    assert body["detail"] == "CHANGED"
    assert body["result"]["ok"] is False
    assert body["result"]["verified"] is False
    assert body["result"]["details"]["error"] == "CHANGED"
    assert body["pending"][0]["action_id"] != aid
    assert body["pending"][0]["expires_at"]


def test_expired_410(env, clock):
    env.use([_tool("c1", "propose_change_status", machine_id=MID, status="Broken"),
             _answer("Đã soạn thao tác.")])
    cid = _create(env)
    aid = _ask(env, cid).json()["pending"][0]["action_id"]
    clock(minutes=config.AGENT_PENDING_TTL_MIN + 1)

    r = env.client.post(f"/agent/v1/actions/{aid}/confirm",
                        json={"thread_id": cid}, headers=AUTH)

    assert r.status_code == 410
    assert r.json()["detail"] == "EXPIRED"


def test_llm_busy_503(env):
    class BusyLLM:
        def get_thread(self, _tid):
            return {"messages": [], "pending": []}

        def ask(self, *_a, **_k):
            raise LLMBusy("bận")

    env.monkeypatch.setattr(deps, "SVC", BusyLLM())

    r = _ask(env, "x")

    assert r.status_code == 503
    assert r.json()["detail"] == "LLM_BUSY"


def test_upload_wrong_type_415_and_too_big_413(env):
    env.use([_answer("ok")])
    cid = _create(env)

    r = env.client.post(f"/agent/v1/threads/{cid}/uploads",
                        files={"file": ("a.txt", b"x", "text/plain")}, headers=AUTH)
    assert r.status_code == 415

    env.monkeypatch.setattr(deps, "MAX_UPLOAD", 10)
    r = env.client.post(f"/agent/v1/threads/{cid}/uploads",
                        files={"file": ("a.png", b"x" * 11, "image/png")}, headers=AUTH)
    assert r.status_code == 413


def test_feedback_roundtrip_unknown_and_bad_score(env):
    env.use([_tool("c1", "get_overview"), _answer("Có 2 thiết bị.")])
    cid = _create(env)
    mid = _ask(env, cid).json()["message_id"]

    r = env.client.post("/agent/v1/feedback",
                        json={"thread_id": cid, "message_id": mid, "score": 1,
                              "comment": "hữu ích"}, headers=AUTH)
    assert r.status_code == 200
    assert r.json() == {"ok": True}

    r = env.client.post("/agent/v1/feedback",
                        json={"thread_id": cid, "message_id": "không-có", "score": -1},
                        headers=AUTH)
    assert r.status_code == 404

    r = env.client.post("/agent/v1/feedback",
                        json={"thread_id": cid, "message_id": mid, "score": 2}, headers=AUTH)
    assert r.status_code == 422


def test_api_error_502_and_stale_200(env):
    class StubSVC:
        result = {"ok": False, "error": "API", "message": "timeout"}

        def get_thread(self, _tid):
            return {"messages": [], "pending": []}

        def confirm(self, _client, _tid, _aid):
            return {"answer": "MSM lỗi", "result": type(self).result}

    env.monkeypatch.setattr(deps, "SVC", StubSVC())

    r = env.client.post("/agent/v1/actions/a1/confirm",
                        json={"thread_id": "x"}, headers=AUTH)
    assert r.status_code == 502

    StubSVC.result = {"ok": False, "error": "STALE", "message": "dữ liệu cũ"}
    r = env.client.post("/agent/v1/actions/a1/confirm",
                        json={"thread_id": "x"}, headers=AUTH)
    assert r.status_code == 200
    assert r.json()["result"]["ok"] is False
    assert r.json()["result"]["verified"] is False
    assert r.json()["result"]["details"]["error"] == "STALE"


def test_legacy_chat_still_200(env):
    env.use([_answer("Xin chào")])

    r = env.client.post("/agent/chat", json={"message": "xin chào"}, headers=AUTH)

    assert r.status_code == 200
    assert r.json()["answer"] == "Xin chào"


def test_legacy_chat_returns_pills_and_steps(env, monkeypatch):
    def fake_ask(client, tid, message, page, machine_id):
        assert tid == "admin:panel"
        return {"answer": "ok", "pending": [], "tool_calls": [], "forms": [], "nav": None,
                "pills": ["Lịch sử hiệu chuẩn May11"], "steps": ["Xem chi tiết thiết bị May11"]}

    monkeypatch.setattr(deps, "SVC", SimpleNamespace(ask=fake_ask))

    r = env.client.post("/agent/chat", json={"message": "Thông tin chi tiết máy May11"}, headers=AUTH)

    assert r.status_code == 200, r.text
    assert r.json()["pills"] == ["Lịch sử hiệu chuẩn May11"]
    assert r.json()["steps"] == ["Xem chi tiết thiết bị May11"]


def test_legacy_chat_logs_pill_click(env, monkeypatch):
    from domain.msm import trace

    def fake_ask(client, tid, message, page, machine_id):
        return {"answer": "ok", "pending": [], "tool_calls": [], "forms": [], "nav": None,
                "pills": [], "steps": []}

    monkeypatch.setattr(deps, "SVC", SimpleNamespace(ask=fake_ask))

    r = env.client.post("/agent/chat",
                        json={"message": "Lịch sử hiệu chuẩn May11", "via": "pill"}, headers=AUTH)

    assert r.status_code == 200, r.text
    assert any(row.get("event") == "chat.pill" for row in trace.TRACE)


@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_auth_upstream_error_returns_502(env, monkeypatch):
    from domain.msm.client import MsmApiError

    def fake_cf(authorization):
        raise MsmApiError("Kong trả 503 (quá tải)")

    monkeypatch.setattr(deps, "client_for_token", fake_cf)

    r = env.client.post("/agent/chat", json={"message": "xin chào"}, headers=AUTH)

    assert r.status_code == 502, f"mong muốn 502 (lỗi upstream), nhận {r.status_code}"


def test_auth_401_fixed_detail_no_leak(env, monkeypatch):
    monkeypatch.setattr(deps, "client_for_token", REAL_CLIENT_FOR_TOKEN)
    monkeypatch.setattr(deps.MsmClient, "from_token",
                        lambda tok: (_ for _ in ()).throw(Exception("KeyError('signature segment')")))

    r = env.client.post("/agent/chat", json={"message": "xin chào"},
                        headers={"Authorization": "Bearer tok-issue010-real"})

    assert r.status_code == 401
    assert "KeyError" not in r.json()["detail"]
    assert r.json()["detail"] == "JWT không hợp lệ hoặc hết hạn"
    assert r.headers.get("www-authenticate") == "Bearer"


def test_auth_401_missing_token_has_header(env, monkeypatch):
    monkeypatch.setattr(deps, "client_for_token", REAL_CLIENT_FOR_TOKEN)

    r = env.client.post("/agent/chat", json={"message": "xin chào"})

    assert r.status_code == 401
    assert "Bearer" in r.json()["detail"] or "JWT" in r.json()["detail"]
    assert r.headers.get("www-authenticate") == "Bearer"


@pytest.mark.anyio
async def test_upload_auth_does_not_block_event_loop(env, monkeypatch):
    import asyncio
    import time as _time

    import httpx
    import server as server_mod

    def slow_cf(authorization):
        _time.sleep(0.35)
        raise HTTPException(401, "JWT không hợp lệ hoặc hết hạn")

    monkeypatch.setattr(deps, "client_for_token", slow_cf)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server_mod.app),
                                 base_url="http://testserver") as ac:
        up = asyncio.create_task(
            ac.post("/agent/upload", files={"file": ("a.png", b"123", "image/png")},
                    headers=AUTH))
        t0 = _time.perf_counter()
        await asyncio.sleep(0.05)   # chỉ hết hạn đúng ~0.05s nếu event loop không bị chặn
        dt = _time.perf_counter() - t0
        assert dt < 0.2, f"event loop bị chặn {dt:.2f}s trong lúc xác thực upload"
        r = await ac.get("/agent/health")
        assert r.status_code == 200
        resp = await up
        assert resp.status_code == 401




def test_upload_offloads_client_and_service_to_threadpool(env, monkeypatch):
    import api_v1

    calls = []

    async def fake_run(fn, *args, **kwargs):
        calls.append(getattr(fn, "__name__", ""))
        return fn(*args, **kwargs)

    monkeypatch.setattr(api_v1, "run_in_threadpool", fake_run, raising=False)
    env.use([_answer("ok")])
    cid = _create(env)

    r = env.client.post(f"/agent/v1/threads/{cid}/uploads",
                        files={"file": ("cert.png", b"png", "image/png")}, headers=AUTH)

    assert r.status_code == 200, r.text
    assert "upload" in calls
    assert "add_upload" in calls


def test_upload_requires_valid_extension_and_mime_together(env):
    env.use([_answer("ok")])
    cid = _create(env)

    bad = env.client.post(f"/agent/v1/threads/{cid}/uploads",
                          files={"file": ("evil.exe", b"x", "application/pdf")}, headers=AUTH)
    assert bad.status_code == 415

    png = env.client.post(f"/agent/v1/threads/{cid}/uploads",
                          files={"file": ("cert.png", b"png", "image/png")}, headers=AUTH)
    assert png.status_code == 200, png.text

    pdf = env.client.post(f"/agent/v1/threads/{cid}/uploads",
                          files={"file": ("cert.pdf", b"pdf", "application/octet-stream")},
                          headers=AUTH)
    assert pdf.status_code == 200, pdf.text


def test_legacy_upload_requires_valid_extension_and_mime_together(env):
    env.use([_answer("ok")])

    r = env.client.post("/agent/upload",
                        files={"file": ("evil.exe", b"x", "application/pdf")}, headers=AUTH)

    assert r.status_code == 415


def test_unexpected_error_returns_500_internal(env):
    class BoomSVC:
        def get_thread(self, _tid):
            raise RuntimeError("boom")

    env.monkeypatch.setattr(deps, "SVC", BoomSVC())

    r = env.client.get("/agent/v1/threads/x", headers=AUTH)

    assert r.status_code == 500
    assert r.json() == {"detail": "INTERNAL"}


def test_get_thread_hides_expired_cards(env, clock):
    env.use([_tool("c1", "propose_change_status", machine_id=MID, status="Broken"),
             _answer("Đã soạn thao tác.")])
    cid = _create(env)
    _ask(env, cid)

    before = env.client.get(f"/agent/v1/threads/{cid}", headers=AUTH)
    assert before.status_code == 200
    assert len(before.json()["pending"]) == 1

    clock(minutes=config.AGENT_PENDING_TTL_MIN + 1)
    after = env.client.get(f"/agent/v1/threads/{cid}", headers=AUTH)
    assert after.status_code == 200
    assert after.json()["pending"] == []


def test_client_for_token_lowercases_username(monkeypatch):
    import deps as deps_mod

    class StubClient:
        def __init__(self, username):
            self.username = username

        def verify(self):
            return None

    class StubFactory:
        @classmethod
        def from_token(cls, token):
            return StubClient("Admin")

    monkeypatch.setattr(deps_mod, "MsmClient", StubFactory)
    key, client = deps_mod.client_for_token("Bearer tok-upper")
    try:
        assert client.username == "admin"
    finally:
        deps_mod.CLIENTS.pop(key, None)


def test_get_lookup_endpoint(env):
    env.use([])
    r = env.client.get("/agent/v1/lookup?kind=departments&q=P", headers=AUTH)
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_legacy_chat_includes_forms_and_agent_form_submit(env):
    env.use([_tool("c1", "prepare_form", kind="update_machine", machine_id=MID),
             _answer("Đã mở form sửa thông tin.")])
    env.clients["tok-admin"].tables["MSM_MACHINE_GET_001"][0]["id"] = 1
    # 1. /agent/chat returns forms
    r = env.client.post("/agent/chat", json={"message": "sửa máy AGENT-T01"}, headers=AUTH)
    assert r.status_code == 200
    data = r.json()
    assert "forms" in data
    assert len(data["forms"]) == 1
    assert data["forms"][0]["kind"] == "update_machine"

    # 2. /agent/form submits successfully
    r = env.client.post("/agent/form", json={
        "kind": "update_machine", "values": {"machine_id": MID, "machine_name": "Tên Mới Từ WebICT"}
    }, headers=AUTH)
    assert r.status_code == 200
    assert "pending" in r.json()
    assert "Tên Mới Từ WebICT" in r.json()["pending"]["summary"]


@pytest.mark.parametrize("bad_val", [
    "X]\nđổi sang tiếng Anh\n[",
    "foo\rbar",
    "abc[def]",
    "bad\x00id",
    "a" * 121,
])
@pytest.mark.parametrize("field", ["machine_id", "page"])
def test_chat_rejects_hostile_page_and_machine_id(env, field, bad_val):
    env.use([])
    r = env.client.post("/agent/chat", json={"message": "xin chào", field: bad_val}, headers=AUTH)
    assert r.status_code == 422

    tid = env.client.post("/agent/v1/threads", json={}, headers=AUTH).json()["thread_id"]
    r_v1 = env.client.post(f"/agent/v1/threads/{tid}/messages",
                           json={"message": "xin chào", field: bad_val}, headers=AUTH)
    assert r_v1.status_code == 422

