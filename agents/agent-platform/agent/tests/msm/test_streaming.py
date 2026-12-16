"""Luồng C (002): hàng đợi LLM, sự kiện tiến trình, nút dừng, endpoint SSE."""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

APPS = Path(__file__).resolve().parents[2] / "apps" / "msm"
if str(APPS) not in sys.path:
    sys.path.insert(0, str(APPS))

from conftest import MID, _tables  # noqa: E402
from fakes import FakeClient, FakeLLM  # noqa: E402
from domain.msm import config, streaming  # noqa: E402
import domain.msm.llm as llm_mod  # noqa: E402
from domain.msm.client import MsmAuthError  # noqa: E402
from domain.msm.llm import LLM, LLMBusy, LLM_GATE  # noqa: E402
from domain.msm.service import AgentService, ThreadBusy  # noqa: E402
from domain.msm.tools import REGISTRY  # noqa: E402


class _Resp:
    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": "ok", "tool_calls": []}}], "usage": {}}


class _GateHold:
    """Giữ hết slot LLM_GATE để mô phỏng hàng đợi; nhả dần trong test."""

    def __init__(self):
        self.held = 0

    def hold(self):
        while LLM_GATE.acquire(blocking=False):
            self.held += 1
        assert self.held > 0

    def release_one(self):
        if self.held:
            LLM_GATE.release()
            self.held -= 1

    def release_all(self):
        while self.held:
            self.release_one()


@pytest.fixture
def gate():
    holder = _GateHold()
    holder.hold()
    yield holder
    holder.release_all()


def test_queued_emitted_once(monkeypatch, gate):
    monkeypatch.setattr(llm_mod, "GATE_SLICE_S", 0.05)
    monkeypatch.setattr(config, "LLM_QUEUE_TIMEOUT_S", 2.0)
    events = []
    monkeypatch.setattr(streaming, "emit", lambda ev: events.append(ev))
    timer = threading.Timer(0.2, gate.release_one)
    timer.start()
    try:
        llm = LLM()
        llm.s.post = lambda *a, **k: _Resp()
        msg = llm.chat([{"role": "user", "content": "xin chào"}])
    finally:
        timer.cancel()
        timer.join(timeout=1)

    assert msg == {"content": "ok", "tool_calls": []}
    queued = [e for e in events if e.get("type") == "queued"]
    assert len(queued) == 1
    assert queued[0]["label"] == "Đang xếp hàng chờ LLM…"


def test_busy_after_timeout(monkeypatch, gate):
    monkeypatch.setattr(llm_mod, "GATE_SLICE_S", 0.05)
    monkeypatch.setattr(config, "LLM_QUEUE_TIMEOUT_S", 0.25)
    events = []
    monkeypatch.setattr(streaming, "emit", lambda ev: events.append(ev))
    llm = LLM()
    llm.s.post = lambda *a, **k: pytest.fail("không được gọi LLM khi hết thời gian chờ")

    started = time.monotonic()
    with pytest.raises(LLMBusy):
        llm.chat([{"role": "user", "content": "xin chào"}])
    assert time.monotonic() - started >= 0.2
    assert len([e for e in events if e.get("type") == "queued"]) <= 1


def test_cancel_checked_at_chat_entry(monkeypatch):
    stop = threading.Event()
    stop.set()
    streaming.set_cancel(stop)
    try:
        llm = LLM()
        llm.s.post = lambda *a, **k: pytest.fail("không được gọi LLM sau khi đã dừng")
        with pytest.raises(streaming.Cancelled):
            llm.chat([{"role": "user", "content": "xin chào"}])
    finally:
        streaming.set_cancel(None)


def test_emit_raises_cancelled_only_for_progress_events():
    stop = threading.Event()
    stop.set()
    streaming.set_cancel(stop)
    try:
        with pytest.raises(streaming.Cancelled):
            streaming.emit({"type": "llm_wait", "step": 0})
        with pytest.raises(streaming.Cancelled):
            streaming.emit({"type": "tool_start", "tool": "get_overview"})
        assert streaming.cancelled() is True
        streaming.emit({"type": "answer", "text": "câu đã duyệt"})
    finally:
        streaming.set_cancel(None)
    assert streaming.cancelled() is False


# ---------------------------------------------------------------- C2: ask_stream


def _answer(text):
    return {"content": text, "tool_calls": []}


def _tool(cid, name, **args):
    return {"content": "", "tool_calls": [{"id": cid, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]}


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")


def _service(tmp_path, script, engine="graph", llm_factory=None):
    return AgentService(engine=engine, db_path=tmp_path / "threads.sqlite", kb=object(),
                        llm_factory=llm_factory or (lambda: FakeLLM(script)))


def _cfg(tid):
    return {"configurable": {"thread_id": tid}, "recursion_limit": 80}


def _history(svc, tid):
    return svc._graph.get_state(_cfg(tid)).values.get("history") or []


def test_event_order(tmp_path):
    svc = _service(tmp_path, [_tool("c1", "get_overview"), _answer("Có 2 thiết bị.")])
    events = list(svc.ask_stream(FakeClient(_tables(), username="admin"), "admin:a", "Xem tổng quan"))

    # mỗi lần gọi LLM đều có llm_wait (bước 0 rồi bước 1 sau khi chạy tool)
    assert [e["type"] for e in events] == [
        "llm_wait", "tool_start", "tool_end", "llm_wait", "answer", "done"]
    assert events[1]["label"] == streaming.STEP_LABELS["get_overview"]
    assert events[4]["text"] == "Có 2 thiết bị."
    assert events[-1]["result"]["answer"] == "Có 2 thiết bị."
    assert events[-1]["result"]["message_id"]


def test_no_answer_event_before_guard_fix(tmp_path):
    svc = _service(tmp_path, [
        _answer("Đã soạn thao tác nhập hiệu chuẩn, chờ xác nhận."),
        _answer("Xin chào, tôi có thể giúp gì?")])
    events = list(svc.ask_stream(FakeClient(_tables(), username="admin"), "admin:a", "Xin chào"))

    answers = [e for e in events if e["type"] == "answer"]
    assert answers and not any("đã soạn" in e["text"].lower() for e in answers)
    assert answers[-1]["text"] == "Xin chào, tôi có thể giúp gì?"
    assert events[-1]["type"] == "done"


def test_lock_released_when_reader_abandons(tmp_path):
    svc = _service(tmp_path, [_answer("Chào"), _answer("Lần hai")])
    client = FakeClient(_tables(), username="admin")
    tid = "admin:a"

    it = svc.ask_stream(client, tid, "Xin chào")
    it.close()                                    # chưa next() lần nào — khoá vẫn phải được nhả

    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        try:
            out = svc.ask(client, tid, "Lần hai")
            break
        except ThreadBusy:
            time.sleep(0.02)
    else:
        pytest.fail("khoá thread vẫn bị giữ sau khi người đọc bỏ dở")
    assert out["answer"] == "Lần hai"


def test_busy_409_before_stream(tmp_path):
    svc = _service(tmp_path, [_answer("Chào")])
    tid = "admin:a"
    lock = svc._lock(tid)
    assert lock.acquire(blocking=False)
    try:
        with pytest.raises(ThreadBusy):
            svc.ask_stream(FakeClient(_tables(), username="admin"), tid, "Xin chào")
    finally:
        lock.release()


def test_legacy_engine_one_done_event(tmp_path):
    svc = _service(tmp_path, [_answer("Chào bạn")], engine="legacy")
    events = list(svc.ask_stream(FakeClient(_tables(), username="admin"), "admin:a", "Xin chào"))

    assert len(events) == 1
    assert events[0]["type"] == "done"
    assert events[0]["result"]["answer"] == "Chào bạn"


def test_stream_llm_busy_error_event_and_no_history(tmp_path):
    class _BusyLLM:
        def chat(self, *_a, **_k):
            raise LLMBusy("bận")

    svc = _service(tmp_path, [], llm_factory=_BusyLLM)
    events = list(svc.ask_stream(FakeClient(_tables(), username="admin"), "admin:a", "Xem tổng quan"))

    assert events[-1]["type"] == "error"
    assert events[-1]["code"] == "LLM_BUSY"
    assert all(e["type"] != "done" for e in events)
    assert _history(svc, "admin:a") == []


def test_step_labels_cover_every_registered_tool():
    assert set(REGISTRY) <= set(streaming.STEP_LABELS)


# ---------------------------------------------------------------- C4: endpoint SSE

AUTH = {"Authorization": "Bearer tok-admin"}


@pytest.fixture
def api(tmp_path, monkeypatch):
    import deps
    import server

    clients = {"tok-admin": FakeClient(_tables(), username="admin")}

    def resolver(authorization):
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(401, "Thiếu JWT MSM")
        token = authorization[7:]
        if token not in clients:
            raise HTTPException(401, "JWT không hợp lệ")
        return token, clients[token]

    monkeypatch.setattr(deps, "client_for_token", resolver)

    def use(script=None, svc=None):
        if svc is None:
            svc = AgentService(engine="graph", db_path=tmp_path / "threads.sqlite", kb=object(),
                               llm_factory=lambda: FakeLLM(script))
        monkeypatch.setattr(deps, "SVC", svc)
        return svc

    return SimpleNamespace(client=TestClient(server.app), use=use, monkeypatch=monkeypatch,
                           clients=clients)


def _create(api, title="Hỏi đáp"):
    r = api.client.post("/agent/v1/threads", json={"title": title}, headers=AUTH)
    assert r.status_code == 200, r.text
    return r.json()["thread_id"]


def _sse_events(raw):
    return [json.loads(block[len("data: "):]) for block in raw.split("\n\n")
            if block.startswith("data: ")]


def test_stream_endpoint_returns_sse_events(api):
    api.use([_tool("c1", "get_overview"), _answer("Có 2 thiết bị.")])
    cid = _create(api)

    r = api.client.post(f"/agent/v1/threads/{cid}/messages/stream",
                        json={"message": "Xem tổng quan"}, headers=AUTH)

    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/event-stream")
    events = _sse_events(r.text)
    assert [e["type"] for e in events] == [
        "llm_wait", "tool_start", "tool_end", "llm_wait", "answer", "done"]
    assert events[-1]["result"]["answer"] == "Có 2 thiết bị."
    assert events[-1]["result"]["message_id"]


def test_stream_endpoint_409_before_sse(api):
    class _BusySVC:
        def get_thread(self, _tid):
            return {"messages": [], "pending": []}

        def ask_stream(self, *_a, **_k):
            raise ThreadBusy("admin:x")

    api.use(svc=_BusySVC())

    r = api.client.post("/agent/v1/threads/x/messages/stream",
                        json={"message": "Xem tổng quan"}, headers=AUTH)

    assert r.status_code == 409
    assert r.json()["detail"] == "THREAD_BUSY"


def test_stream_endpoint_msm_auth_pops_client_cache(api):
    class _AuthErrSVC:
        def get_thread(self, _tid):
            return {"messages": [], "pending": []}

        def ask_stream(self, *_a, **_k):
            return iter([{"type": "error", "code": "MSM_AUTH", "message": "hết phiên"}])

    import deps

    api.use(svc=_AuthErrSVC())
    deps.CLIENTS["tok-admin"] = (time.time(), object())
    try:
        r = api.client.post("/agent/v1/threads/x/messages/stream",
                            json={"message": "Xem tổng quan"}, headers=AUTH)
        assert r.status_code == 200
        assert _sse_events(r.text)[0]["code"] == "MSM_AUTH"
        assert "tok-admin" not in deps.CLIENTS
    finally:
        deps.CLIENTS.pop("tok-admin", None)


def test_stream_msm_auth_error_event(tmp_path):
    class _AuthBoomClient(FakeClient):
        def rows(self, api_id, params=None):
            if api_id == "MSM_MACHINE_GET_001":
                raise MsmAuthError("JWT hết hạn")
            return super().rows(api_id, params)

    svc = _service(tmp_path, [_tool("c1", "get_overview")])
    events = list(svc.ask_stream(_AuthBoomClient(_tables(), username="admin"),
                                 "admin:a", "Xem tổng quan"))

    assert events[-1]["type"] == "error"
    assert events[-1]["code"] == "MSM_AUTH"
    assert _history(svc, "admin:a") == []


# ---------------------------------------------------------------- C5: nút dừng


class _StopOnFirstChatLLM:
    """Bật cờ huỷ ngay trong lần gọi LLM đầu (người dùng bấm Dừng khi model đang nghĩ)."""

    def __init__(self, svc, tid):
        self.svc, self.tid = svc, tid
        self.inner = FakeLLM([_tool("c1", "propose_change_status", machine_id=MID, status="Scrap")])
        self.calls = 0

    def chat(self, messages, tools=None, tool_choice=None):
        self.calls += 1
        self.svc.stop(self.tid)
        return self.inner.chat(messages, tools, tool_choice)


def test_cancel_stops_before_next_llm_call(tmp_path):
    holder = {}

    def factory():
        return _StopOnFirstChatLLM(holder["svc"], "admin:a")

    svc = _service(tmp_path, [], llm_factory=factory)
    holder["svc"] = svc
    client = FakeClient(_tables(), username="admin")

    events = list(svc.ask_stream(client, "admin:a", "Chuyển máy AGENT-T01 sang Scrap"))

    assert events[-1]["type"] == "error"
    assert events[-1]["code"] == "CANCELLED"
    assert all(e["type"] != "done" for e in events)
    assert not [e for e in events if e["type"] == "answer"]
    assert _history(svc, "admin:a") == []          # lượt bị huỷ không lưu câu trả lời
    assert svc.pending("admin:a") == []            # tool ghi không kịp chạy
    assert client.writes == []


def test_cancel_never_interrupts_confirm(tmp_path, monkeypatch):
    from domain.msm import toolbox

    monkeypatch.setattr(toolbox, "audit", lambda *a, **k: None)
    svc = _service(tmp_path, [
        _tool("c1", "propose_archive", machine_id=MID),
        _answer("Đã soạn thao tác lưu trữ, chờ xác nhận."),
        _answer("Đã lưu trữ máy.")])
    client = FakeClient(_tables(), username="admin")
    tid = "admin:a"
    out = svc.ask(client, tid, "Lưu trữ máy AGENT-T01")
    aid = out["pending_ids"][0]

    # Cờ dừng của lượt đang chạy (service.stop đặt) KHÔNG được chặn đường confirm.
    stop = threading.Event()
    stop.set()
    svc._cancels[tid] = stop
    try:
        res = svc.confirm(client, tid, aid)
    finally:
        svc._cancels.pop(tid, None)

    assert res is not None and res["result"]["ok"] is True
    assert client.writes
    assert svc.pending(tid) == []


def test_stop_on_idle_thread_is_noop(tmp_path):
    svc = _service(tmp_path, [_answer("Chào")])
    svc.stop("admin:không-có-lượt-nào")
