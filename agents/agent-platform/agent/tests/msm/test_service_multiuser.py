"""Đa người dùng trong AgentService: khoá không chờ, hết hạn thẻ, index thread, góp ý, LLM bận."""
import datetime as dt
import json
import threading

import pytest

from conftest import MID, _tables
from fakes import BlockingFakeLLM, FakeClient, FakeLLM
from domain.msm import config, rules as domain, service
from domain.msm.service import AgentService


def _answer(content):
    return {"content": content, "tool_calls": []}


def _tool(cid, name, **args):
    return {"content": "", "tool_calls": [{"id": cid, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]}


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")


@pytest.fixture(autouse=True)
def _audit(monkeypatch):
    from domain.msm import toolbox
    calls = []
    monkeypatch.setattr(toolbox, "audit", lambda user, pa, res: calls.append((user, pa, res)))
    return calls


def _factory(script):
    def make():
        return FakeLLM(script)
    return make


def _service(tmp_path, script=None, factory=None):
    return AgentService(engine="graph", db_path=tmp_path / "threads.sqlite", kb=object(),
                        llm_factory=factory or _factory(script or [_answer("ok")]))


def test_sqlite_connections_use_30s_timeout(tmp_path, monkeypatch):
    import sqlite3 as real_sqlite3

    calls = []
    real_connect = real_sqlite3.connect

    def connect(*args, **kwargs):
        calls.append(kwargs)
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(service.sqlite3, "connect", connect)
    _service(tmp_path, [_answer("ok")])

    assert len(calls) >= 2
    assert all(call.get("timeout") == 30 for call in calls)


def test_thread_busy_raises(tmp_path):
    started, release = threading.Event(), threading.Event()
    made = {}

    def factory():
        if "a" not in made:
            made["a"] = BlockingFakeLLM([_tool("c1", "get_overview"), _answer("A xong")],
                                        started, release)
            return made["a"]
        return FakeLLM([_tool("c1", "get_overview"), _answer("B xong")])

    svc = _service(tmp_path, factory=factory)
    client_a = FakeClient(_tables(), username="admin")
    client_b = FakeClient(_tables(), username="admin")
    errors = []

    def run_a():
        try:
            svc.ask(client_a, "admin:a", "Xem tổng quan A")
        except Exception as e:                            # noqa: BLE001 — ghi lại để assert
            errors.append(e)

    t = threading.Thread(target=run_a)
    t.start()
    assert started.wait(5), "luồng A chưa gọi LLM"
    with pytest.raises(service.ThreadBusy):
        svc.ask(client_a, "admin:a", "Câu thứ hai cùng thread")

    out_b = svc.ask(client_b, "admin:b", "Xem tổng quan B")
    assert out_b["answer"] == "B xong"

    release.set()
    t.join(5)
    assert not t.is_alive()
    assert errors == []


def test_pending_expires(tmp_path, clock, _audit):
    script = [_tool("c1", "propose_change_status", machine_id=MID, status="Broken"),
              _answer("Đã soạn thao tác chuyển máy sang Broken.")]
    client = FakeClient(_tables(), username="admin")
    svc = _service(tmp_path, script)
    out = svc.ask(client, "admin:a", "Chuyển máy AGENT-T01 sang Broken")
    aid = out["pending_ids"][0]

    clock(minutes=config.AGENT_PENDING_TTL_MIN + 1)
    res = svc.confirm(client, "admin:a", aid)

    assert res is not None
    assert res["result"]["ok"] is False
    assert res["result"]["error"] == "EXPIRED"
    assert client.writes == []
    assert svc.pending("admin:a") == []
    assert _audit and _audit[-1][2]["ok"] is False


def test_confirm_twice_second_none(tmp_path):
    script = [_tool("c1", "propose_archive", machine_id=MID),
              _answer("Đã soạn thao tác lưu trữ AGENT-T01."),
              _answer("Đã lưu trữ AGENT-T01.")]
    client = FakeClient(_tables(), username="admin")
    svc = _service(tmp_path, script)
    out = svc.ask(client, "admin:a", "Lưu trữ máy AGENT-T01")
    aid = out["pending_ids"][0]

    first = svc.confirm(client, "admin:a", aid)
    assert first["result"]["ok"] is True
    n_writes = len(client.writes)
    assert n_writes > 0

    assert svc.confirm(client, "admin:a", aid) is None
    assert len(client.writes) == n_writes
    assert svc.pending("admin:a") == []


def test_threads_index(tmp_path, clock):
    svc = _service(tmp_path, [_answer("ok")])
    admin = FakeClient(_tables(), username="admin")
    bob = FakeClient(_tables(), username="bob")
    long_q = "câu hỏi rất dài " * 8

    svc.ask(admin, "admin:a", "câu hỏi một")
    clock(minutes=1)
    svc.ask(admin, "admin:b", long_q)
    clock(minutes=1)
    svc.ask(bob, "bob:a", "câu của bob")

    rows = svc.list_threads("admin")
    assert [r["thread_id"] for r in rows] == ["admin:b", "admin:a"]
    assert rows[0]["title"] == long_q[:60]
    assert all({"thread_id", "title", "created_at", "updated_at"} <= set(r) for r in rows)


def test_feedback_roundtrip(tmp_path):
    from domain.msm.feedback import FeedbackStore

    script = [_tool("c1", "get_overview"), _answer("Có 2 thiết bị trong hệ thống.")]
    client = FakeClient(_tables(), username="admin")
    svc = _service(tmp_path, script)
    out = svc.ask(client, "admin:a", "Xem tổng quan")
    mid = out["message_id"]
    assert mid

    svc.feedback("admin", "admin:a", mid, 1, "hữu ích")

    rows = FeedbackStore(config.DATA_DIR / "feedback.sqlite").all()
    assert len(rows) == 1
    row = rows[0]
    assert row["username"] == "admin"
    assert row["thread_id"] == "admin:a"
    assert row["message_id"] == mid
    assert row["score"] == 1
    assert row["comment"] == "hữu ích"
    assert row["question"] == "Xem tổng quan"
    assert row["answer"] == "Có 2 thiết bị trong hệ thống."
    assert json.loads(row["tool_calls_json"])[0]["tool"] == "get_overview"
    assert row["ts"] and "id" in row


def test_feedback_unknown_message_keyerror(tmp_path):
    script = [_tool("c1", "get_overview"), _answer("Có 2 thiết bị trong hệ thống.")]
    client = FakeClient(_tables(), username="admin")
    svc = _service(tmp_path, script)
    svc.ask(client, "admin:a", "Xem tổng quan")

    with pytest.raises(KeyError):
        svc.feedback("admin", "admin:a", "không-có-message-này", 1)


def test_llm_busy(monkeypatch):
    from domain.msm import llm

    gate = threading.BoundedSemaphore(1)
    gate.acquire()
    monkeypatch.setattr(llm, "LLM_GATE", gate)
    monkeypatch.setattr(config, "LLM_QUEUE_TIMEOUT_S", 0.1)
    try:
        with pytest.raises(llm.LLMBusy):
            llm.LLM().chat([{"role": "user", "content": "xin chào"}])
    finally:
        gate.release()


def test_llm_busy_after_write_no_second_write(tmp_path):
    from domain.msm import llm as llm_mod

    class BusyPhraseLLM:
        def __init__(self):
            self.inner = FakeLLM([_tool("c1", "propose_archive", machine_id=MID),
                                  _answer("Đã soạn thao tác lưu trữ AGENT-T01."),
                                  _answer("không bao giờ tới đây")])
            self.n = 0

        def chat(self, messages, tools=None, tool_choice=None):
            self.n += 1
            if self.n == 3:                       # lượt LLM diễn đạt kết quả ở nút execute
                raise llm_mod.LLMBusy("hệ thống đang bận")
            return self.inner.chat(messages, tools, tool_choice)

    client = FakeClient(_tables(), username="admin")
    svc = _service(tmp_path, factory=BusyPhraseLLM)
    out = svc.ask(client, "admin:a", "Lưu trữ máy AGENT-T01")
    aid = out["pending_ids"][0]

    res = svc.confirm(client, "admin:a", aid)

    assert res is not None
    assert res["result"]["ok"] is True
    assert res["answer"]
    assert svc.pending("admin:a") == []
    assert len(client.writes) == 1                    # thao tác chỉ ghi đúng một lần

    assert svc.confirm(client, "admin:a", aid) is None
    assert len(client.writes) == 1


def test_verify_failure_after_write_reports_written_and_never_rewrites(tmp_path, monkeypatch):
    from domain.msm.client import MsmApiError

    script = [_tool("c1", "propose_archive", machine_id=MID),
              _answer("Đã soạn thao tác lưu trữ AGENT-T01.")]
    client = FakeClient(_tables(), username="admin")
    svc = _service(tmp_path, script)
    out = svc.ask(client, "admin:a", "Lưu trữ máy AGENT-T01")
    aid = out["pending_ids"][0]

    real_rows = client.rows

    def rows(api_id, params=None):
        if api_id == "MSM_MACHINE_ARCHIVE_GET_001":
            raise MsmApiError("đọc lại thất bại")
        return real_rows(api_id, params)

    monkeypatch.setattr(client, "rows", rows)
    res = svc.confirm(client, "admin:a", aid)

    assert res is not None
    assert res["result"]["ok"] is False
    assert res["result"]["written"] is True
    assert res["result"]["steps"] == [{"step": 1, "api": "MSM_MACHINE_UPDATE_ARCHIVE_STATUS_001",
                                       "ok": True, "requestId": "fake", "why": "lưu trữ"}]
    assert res["result"]["verification"]["error"] == "VERIFY_FAILED"
    assert len(client.writes) == 1

    assert svc.confirm(client, "admin:a", aid) is None
    assert len(client.writes) == 1


def test_crash_mid_write_leaves_inflight_card_that_cannot_be_confirmed_again(tmp_path, monkeypatch):
    from domain.msm import actions

    class Crash(Exception):
        pass

    script = [_tool("c1", "propose_archive", machine_id=MID),
              _answer("Đã soạn thao tác lưu trữ AGENT-T01.")]
    client = FakeClient(_tables(), username="admin")
    svc = _service(tmp_path, script)
    out = svc.ask(client, "admin:a", "Lưu trữ máy AGENT-T01")
    aid = out["pending_ids"][0]

    def crash_after_one_write(c, pa):
        s = pa.steps[0]
        c.write(s.api, s.payload, s.verb)
        raise Crash("máy chủ dừng giữa lúc ghi")

    monkeypatch.setattr(actions, "execute", crash_after_one_write)
    with pytest.raises(Crash):
        svc.confirm(client, "admin:a", aid)
    assert len(client.writes) == 1

    fresh = _service(tmp_path, [_answer("ok")])
    assert fresh.pending("admin:a") == []
    thread = fresh.get_thread("admin:a")
    assert [p["action_id"] for p in thread["inflight"]] == [aid]
    assert fresh.confirm(client, "admin:a", aid) is None
    assert len(client.writes) == 1


def test_feedback_username_is_compared_case_insensitively(tmp_path):
    from domain.msm.feedback import FeedbackStore

    script = [_tool("c1", "get_overview"), _answer("Có 2 thiết bị trong hệ thống.")]
    client = FakeClient(_tables(), username="admin")
    svc = _service(tmp_path, script)
    mid = svc.ask(client, "admin:a", "Xem tổng quan")["message_id"]

    svc.feedback("ADMIN", "admin:a", mid, 1, "hữu ích")

    rows = FeedbackStore(config.DATA_DIR / "feedback.sqlite").all()
    assert len(rows) == 1
    assert rows[0]["username"] == "admin"


def test_changed_card_new_expiry(tmp_path, clock):
    script = [_tool("c1", "propose_judge", machine_id=MID, effective="Y"),
              _answer("Đã soạn thao tác phán định.")]
    client = FakeClient(_tables(), username="admin")
    svc = _service(tmp_path, script)
    out = svc.ask(client, "admin:a", "Phán định đạt cho AGENT-T01")
    aid = out["pending_ids"][0]
    old_expires = out["pending"][0]["expires_at"]

    clock(minutes=10)
    client.tables["MSM_MACHINE_GET_001"][0]["nextDueDate"] = domain.parse_date("2027-06-15")
    res = svc.confirm(client, "admin:a", aid)

    assert res["result"]["error"] == "CHANGED"
    new = res["result"]["pending"]
    assert new["action_id"] != aid
    expected = (domain.now() + dt.timedelta(minutes=config.AGENT_PENDING_TTL_MIN)).isoformat()
    assert new["expires_at"] == expected
    assert new["expires_at"] != old_expires
    assert [p["action_id"] for p in svc.pending("admin:a")] == [new["action_id"]]
