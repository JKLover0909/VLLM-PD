"""AgentService: state bền qua restart, file tải lên, song song, lỗi giữa lượt, reset, engine cũ."""
import base64
import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from conftest import MID, MID2, _tables
from fakes import FakeClient, FakeLLM
from domain.msm import config, rules
from domain.msm.client import MsmAuthError
from domain.msm.service import AgentService

CERT = {"certificate_no": "C-1", "calibration_unit": "VMI", "machine_id": MID, "instrument": "Thước",
        "model": "X", "serial": "S", "calibration_date": "2026-10-15", "next_due_date": "2027-05-15",
        "result": "PASS", "result_text": "Đạt"}
PNG = b"\x89PNG\r\n\x1a\nfake-certificate-bytes"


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
    monkeypatch.setattr(toolbox, "audit", lambda *a, **k: None)


def _factory(script, made=None):
    def make():
        llm = FakeLLM(script)
        if made is not None:
            made.append(llm)
        return llm
    return make


def _service(tmp_path, script, engine="graph", db=None, made=None):
    return AgentService(engine=engine, db_path=db or (tmp_path / "threads.sqlite"),
                        kb=object(), llm_factory=_factory(script, made))


def _cfg(tid):
    return {"configurable": {"thread_id": tid}, "recursion_limit": 80}


def _values(svc, tid):
    return svc._graph.get_state(_cfg(tid)).values


def test_pending_survives_restart(tmp_path):
    ask_script = [_tool("c1", "propose_record_calibration", machine_id=MID,
                        calibration_unit="VMI", calibration_date="2026-11-15"),
                  _answer("Đã soạn thao tác nhập hiệu chuẩn, chờ xác nhận.")]
    client = FakeClient(_tables(), username="admin")
    svc1 = _service(tmp_path, ask_script)
    tid = "admin:a"
    out = svc1.ask(client, tid, "Nhập hiệu chuẩn cho AGENT-T01")
    assert out["pending_ids"] and out["pending"][0]["action_id"] == out["pending_ids"][0]
    assert out["message_id"]

    svc2 = _service(tmp_path, [_answer("Đã nhập hiệu chuẩn cho AGENT-T01.")])
    pend = svc2.pending(tid)
    assert [p["action_id"] for p in pend] == out["pending_ids"]

    res = svc2.confirm(client, tid, out["pending_ids"][0])
    assert res is not None and res["result"]["ok"] is True
    assert [api for api, _verb, _payload in client.writes] == [
        "MSM_MACHINE_UPDATE_002", "MSM_MACHINE_CALIB_JUDGE_UPDATE_001"]


def test_upload_survives_restart(tmp_path):
    client = FakeClient(_tables(), username="admin")
    tid = "admin:a"
    svc1 = _service(tmp_path, [])
    saved = svc1.add_upload(client, tid, "cert.png", "u1", PNG, "image/png")
    assert saved == {"name": "cert.png", "url": "u1", "pending_uploads": 1}

    made = []
    svc2 = _service(tmp_path, [_answer(json.dumps(CERT, ensure_ascii=False)),
                               _answer("Chứng chỉ ghi ĐẠT.")], made=made)
    out = svc2.ask(client, tid, "Chứng chỉ này ghi gì?")
    assert out["answer"] == "Chứng chỉ ghi ĐẠT."
    vision = made[0].calls[0]["messages"][0]["content"]
    b64 = base64.b64encode(PNG).decode()
    assert any(part.get("image_url", {}).get("url", "").endswith(b64) for part in vision)


def test_parallel_threads(tmp_path):
    script = []
    for _ in range(5):
        script += [_tool("c1", "get_overview"), _answer("Có 2 thiết bị trong hệ thống.")]
    svc = _service(tmp_path, script)

    def work(tid, base):
        client = FakeClient(_tables(), username="admin")
        for i in range(5):
            svc.ask(client, tid, f"{base} {i}")

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda args: work(*args), [("admin:a", "luồng A"), ("admin:b", "luồng B")]))

    for tid, base in (("admin:a", "luồng A"), ("admin:b", "luồng B")):
        history = _values(svc, tid)["history"]
        assert len(history) == 10
        assert [m["content"] for m in history if m["role"] == "user"] == [f"{base} {i}" for i in range(5)]


class _ErrorOnceLLM:
    def __init__(self, script):
        self.inner = FakeLLM(script)
        self.fail = True

    def chat(self, messages, tools=None, tool_choice=None):
        if self.fail:
            self.fail = False
            raise RuntimeError("LLM tạm lỗi")
        return self.inner.chat(messages, tools, tool_choice)


class _AuthBoomClient(FakeClient):
    def rows(self, api_id, params=None):
        if api_id == "MSM_MACHINE_GET_001":
            raise MsmAuthError("JWT hết hạn")
        return super().rows(api_id, params)


def test_error_midturn_then_next_turn_ok(tmp_path):
    client = FakeClient(_tables(), username="admin")
    tid = "admin:a"
    svc = AgentService(engine="graph", db_path=tmp_path / "threads.sqlite", kb=object(),
                       llm_factory=lambda: _ErrorOnceLLM([
                           _tool("c1", "get_overview"), _answer("Có 2 thiết bị trong hệ thống.")]))
    with pytest.raises(RuntimeError):
        svc.ask(client, tid, "Xem tổng quan")
    out = svc.ask(client, tid, "Xem tổng quan lần nữa")
    assert out["answer"] == "Có 2 thiết bị trong hệ thống."
    history = _values(svc, tid)["history"]
    assert len(history) == 2
    assert [m["content"] for m in history if m["role"] == "user"] == ["Xem tổng quan lần nữa"]

    svc2 = AgentService(engine="graph", db_path=tmp_path / "auth.sqlite", kb=object(),
                        llm_factory=lambda: FakeLLM([_tool("c1", "get_machine_detail", machine_id=MID)]))
    with pytest.raises(MsmAuthError):
        svc2.ask(_AuthBoomClient(_tables(), username="admin"), "admin:a", "Thông tin máy AGENT-T01")


def test_confirm_other_thread_is_none(tmp_path):
    script = [_tool("c1", "propose_change_status", machine_id=MID, status="Scrap"),
              _answer("Đã soạn thao tác chuyển máy sang Scrap.")]
    client = FakeClient(_tables(), username="admin")
    svc = _service(tmp_path, script)
    out = svc.ask(client, "admin:a", "Chuyển máy AGENT-T01 sang Scrap")
    aid = out["pending_ids"][0]

    assert svc.confirm(client, "admin:b", aid) is None
    assert svc.cancel(client, "admin:b", aid) is False
    assert client.writes == []
    assert [p["action_id"] for p in svc.pending("admin:a")] == [aid]


def test_reset_clears_thread(tmp_path):
    script = [_tool("c1", "propose_change_status", machine_id=MID, status="Scrap"),
              _answer("Đã soạn thao tác chuyển máy sang Scrap."),
              _answer("Chào bạn.")]
    client = FakeClient(_tables(), username="admin")
    tid = "admin:a"
    made = []
    svc = _service(tmp_path, script, made=made)
    out = svc.ask(client, tid, "Chuyển máy AGENT-T01 sang Scrap")
    svc.add_upload(client, tid, "cert.png", "u1", PNG, "image/png")

    svc.reset(tid)

    st = _values(svc, tid)
    assert st["history"] == [] and st["entities"] == [] and st["uploads"] == []
    assert [p["action_id"] for p in svc.pending(tid)] == out["pending_ids"]
    again = svc.ask(client, tid, "Xin chào")
    assert again["answer"] == "Chào bạn."
    last = made[0].calls[-1]["messages"]
    assert len(last) == 2 and last[-1]["content"].endswith("Xin chào")


def test_legacy_engine_same_contract(tmp_path):
    script = [_tool("c1", "propose_record_calibration", machine_id=MID,
                    calibration_unit="VMI", calibration_date="2026-11-15"),
              _answer("Đã soạn thao tác nhập hiệu chuẩn."),
              _tool("c2", "propose_record_calibration", machine_id=MID,
                    calibration_unit="VMI", calibration_date="2026-11-15"),
              _answer("Đã soạn thao tác nhập hiệu chuẩn."),
              _answer("Đã nhập hiệu chuẩn cho AGENT-T01.")]
    client = FakeClient(_tables(), username="admin")
    made = []
    svc = _service(tmp_path, script, engine="legacy", made=made)
    tid = "admin:a"

    out1 = svc.ask(client, tid, "Nhập hiệu chuẩn cho AGENT-T01",
                   page="msm-machine-detail", machine_id=MID)
    assert set(out1) >= {"answer", "tool_calls", "pending_ids", "pending", "message_id", "clarify"}
    assert made[0].calls[0]["messages"][-1]["content"].startswith(
        "[Màn hình hiện tại: msm-machine-detail — máy đang mở: AGENT-T01]\n")
    assert [p["action_id"] for p in svc.pending(tid)] == out1["pending_ids"]

    out2 = svc.ask(client, tid, "Nhập hiệu chuẩn cho AGENT-T01 lần nữa")
    assert svc.cancel(client, tid, out2["pending_ids"][0]) is True
    assert svc.cancel(client, tid, out2["pending_ids"][0]) is False

    conf = svc.confirm(client, tid, out1["pending_ids"][0])
    assert set(conf) == {"answer", "result", "pending_ids"}
    assert conf["result"]["ok"] is True
    assert svc.confirm(client, tid, "không-có") is None


def test_idle_timeout_resets_working_memory_without_deadlock(tmp_path):
    script = [
        _tool("c1", "get_machine_detail", machine_id=MID),
        _answer("Máy AGENT-T01 đang hoạt động."),
        _answer("Bạn muốn hỏi lô nào?"),
    ]
    client = FakeClient(_tables(), username="admin")
    made = []
    svc = _service(tmp_path, script, made=made)
    tid = "admin:idle-1"

    svc.ask(client, tid, "Kiểm tra máy AGENT-T01")
    svc.add_upload(client, tid, "cert.png", "u1", PNG, "image/png")
    st1 = _values(svc, tid)
    assert MID in st1["entities"]
    assert len(st1["history"]) == 2

    stale_ts = (rules.now() - dt.timedelta(minutes=31)).isoformat(timespec="seconds")
    with svc._index_lock:
        svc._index.execute(
            "UPDATE threads_index SET updated_at=? WHERE thread_id=?",
            (stale_ts, tid),
        )
        svc._index.commit()

    out2 = svc.ask(client, tid, "lô")
    assert out2["answer"] == "Bạn muốn hỏi lô nào?"
    st2 = _values(svc, tid)
    assert len(st2["history"]) == 2
    assert [m["content"] for m in st2["history"] if m["role"] == "user"] == ["lô"]
    assert st2["entities"] == []
    assert st2["entity_age"] == 0
    assert st2["uploads"] == []


def test_idle_timeout_in_ask_stream_resets_working_memory(tmp_path):
    script = [
        _tool("c1", "get_machine_detail", machine_id=MID),
        _answer("Máy AGENT-T01 đang hoạt động."),
        _answer("Bạn muốn hỏi lô nào?"),
    ]
    client = FakeClient(_tables(), username="admin")
    made = []
    svc = _service(tmp_path, script, made=made)
    tid = "admin:idle-stream"

    svc.ask(client, tid, "Kiểm tra máy AGENT-T01")
    svc.add_upload(client, tid, "cert.png", "u1", PNG, "image/png")

    stale_ts = (rules.now() - dt.timedelta(minutes=31)).isoformat(timespec="seconds")
    with svc._index_lock:
        svc._index.execute(
            "UPDATE threads_index SET updated_at=? WHERE thread_id=?",
            (stale_ts, tid),
        )
        svc._index.commit()

    events = list(svc.ask_stream(client, tid, "lô"))
    assert not [e for e in events if e.get("type") == "error"]
    assert events[-1]["type"] == "done"
    assert events[-1]["result"]["answer"] == "Bạn muốn hỏi lô nào?"

    st2 = _values(svc, tid)
    assert len(st2["history"]) == 2
    assert [m["content"] for m in st2["history"] if m["role"] == "user"] == ["lô"]
    assert st2["entities"] == []
    assert st2["entity_age"] == 0
    assert st2["uploads"] == []
    last_msgs = made[0].calls[-1]["messages"]
    assert len(last_msgs) == 4 and last_msgs[-1]["content"] == "lô"


def test_add_upload_after_idle_timeout_preserves_new_upload_and_refreshes_timestamp(tmp_path):
    script = [
        _tool("c1", "get_machine_detail", machine_id=MID),
        _answer("Máy AGENT-T01 đang hoạt động."),
        _answer("{}"),
        _answer("Đã nhận chứng chỉ."),
        _answer("Đã nhận chứng chỉ."),
    ]
    client = FakeClient(_tables(), username="admin")
    svc = _service(tmp_path, script)
    tid = "admin:upload-idle"

    svc.ask(client, tid, "Kiểm tra máy AGENT-T01")
    svc.add_upload(client, tid, "old.txt", "u-old", b"old", "text/plain")
    assert len(_values(svc, tid)["uploads"]) == 1

    stale_ts = (rules.now() - dt.timedelta(minutes=31)).isoformat(timespec="seconds")
    with svc._index_lock:
        svc._index.execute(
            "UPDATE threads_index SET updated_at=? WHERE thread_id=?",
            (stale_ts, tid),
        )
        svc._index.commit()

    svc.add_upload(client, tid, "new.txt", "u-new", b"new", "text/plain")
    st = _values(svc, tid)
    assert [u["name"] for u in st["uploads"]] == ["new.txt"]
    assert st["history"] == []
    assert svc.list_threads("admin")[0]["updated_at"] > stale_ts

    out = svc.ask(client, tid, "Chứng chỉ này ghi gì?")
    assert out["answer"] == "Đã nhận chứng chỉ."
    assert [u["name"] for u in _values(svc, tid)["uploads"]] == ["new.txt"]


def test_legacy_add_upload_after_idle_timeout_preserves_new_upload_and_refreshes_timestamp(tmp_path):
    script = [
        _tool("c1", "get_machine_detail", machine_id=MID),
        _answer("Máy AGENT-T01 đang hoạt động."),
        _answer("{}"),
        _answer("Đã nhận chứng chỉ."),
        _answer("Đã nhận chứng chỉ."),
    ]
    client = FakeClient(_tables(), username="admin")
    svc = _service(tmp_path, script, engine="legacy")
    tid = "admin:legacy-upload-idle"

    svc.ask(client, tid, "Kiểm tra máy AGENT-T01", page="msm-machine-detail", machine_id=MID)
    svc.add_upload(client, tid, "old.txt", "u-old", b"old", "text/plain")
    ag = svc._agents[tid]
    assert len(ag.tb.uploads) == 1

    stale_ts = (rules.now() - dt.timedelta(minutes=31)).isoformat(timespec="seconds")
    svc._last_active[tid] = stale_ts
    svc.add_upload(client, tid, "new.txt", "u-new", b"new", "text/plain")
    assert [u["name"] for u in ag.tb.uploads] == ["new.txt"]
    assert ag.history == []
    assert svc._last_active[tid] > stale_ts

    out = svc.ask(client, tid, "Chứng chỉ này ghi gì?")
    assert out["answer"] == "Đã nhận chứng chỉ."
    assert [u["name"] for u in ag.tb.uploads] == ["new.txt"]


def test_legacy_idle_timeout_resets_working_memory(tmp_path):
    script = [
        _tool("c1", "get_machine_detail", machine_id=MID),
        _answer("Máy AGENT-T01 đang hoạt động."),
        _answer("Bạn muốn hỏi lô nào?"),
    ]
    client = FakeClient(_tables(), username="admin")
    made = []
    svc = _service(tmp_path, script, engine="legacy", made=made)
    tid = "admin:legacy-idle"

    svc.ask(client, tid, "Kiểm tra máy AGENT-T01", page="msm-machine-detail", machine_id=MID)
    ag = svc._agents[tid]
    assert MID in ag.entities

    svc._last_active[tid] = (rules.now() - dt.timedelta(minutes=31)).isoformat(timespec="seconds")
    out2 = svc.ask(client, tid, "lô")
    assert out2["answer"] == "Bạn muốn hỏi lô nào?"
    assert len(ag.history) == 2
    assert [m["content"] for m in ag.history if m["role"] == "user"] == ["lô"]
    assert ag.entities == []
    assert ag.entity_age == 0
    assert ag.screen_entity is None
    assert ag.chat_entities == []


def _backdate_index(svc, tid, minutes=31):
    stale_ts = (rules.now() - dt.timedelta(minutes=minutes)).isoformat(timespec="seconds")
    with svc._index_lock:
        svc._index.execute("UPDATE threads_index SET updated_at=? WHERE thread_id=?", (stale_ts, tid))
        svc._index.commit()
    return stale_ts


def test_confirm_after_idle_timeout_executes_pending_clears_stale_history_and_refreshes_timestamp(tmp_path):
    script = [
        _tool("c1", "get_machine_detail", machine_id=MID),
        _answer("Máy AGENT-T01 đang hoạt động."),
        _tool("c2", "propose_record_calibration", machine_id=MID,
              calibration_unit="VMI", calibration_date="2026-11-15"),
        _answer("Đã soạn thao tác nhập hiệu chuẩn, chờ xác nhận."),
        _answer("Đã nhập hiệu chuẩn cho AGENT-T01."),
    ]
    client = FakeClient(_tables(), username="admin")
    svc = _service(tmp_path, script)
    tid = "admin:confirm-idle"

    svc.ask(client, tid, "Kiểm tra máy AGENT-T01")
    out = svc.ask(client, tid, "Nhập hiệu chuẩn cho AGENT-T01")
    aid = out["pending_ids"][0]
    st_before = _values(svc, tid)
    assert MID in st_before["entities"]
    assert len(st_before["history"]) == 4

    stale_ts = _backdate_index(svc, tid)
    res = svc.confirm(client, tid, aid)
    assert res is not None and res["result"]["ok"] is True

    st = _values(svc, tid)
    assert st["entities"] == []
    assert [m["content"] for m in st["history"] if m["role"] == "user"] == ["xác nhận"]
    assert svc.list_threads("admin")[0]["updated_at"] > stale_ts


def test_propose_after_idle_timeout_clears_stale_history_and_refreshes_timestamp(tmp_path):
    script = [
        _tool("c1", "get_machine_detail", machine_id=MID),
        _answer("Máy AGENT-T01 đang hoạt động."),
    ]
    client = FakeClient(_tables(), username="admin")
    svc = _service(tmp_path, script)
    tid = "admin:propose-idle"

    svc.ask(client, tid, "Kiểm tra máy AGENT-T01")
    st_before = _values(svc, tid)
    assert MID in st_before["entities"]
    assert len(st_before["history"]) == 2

    stale_ts = _backdate_index(svc, tid)
    res = svc.propose(client, tid, "change_status", {"machine_id": MID, "status": "Scrap"})
    assert "pending" in res

    st = _values(svc, tid)
    assert st["entities"] == []
    assert [m["content"] for m in st["history"] if m["role"] == "user"] == [f"[form] change_status {MID}"]
    assert svc.list_threads("admin")[0]["updated_at"] > stale_ts


DEICTIC_SCRIPT = [
    _tool("c1", "get_machine_detail", machine_id=MID),
    _answer("Máy AGENT-T01 hạn 01/12/2026."),
    _tool("c2", "propose_change_status", machine_id=MID, status="Broken"),
    _answer("Đã soạn thao tác đổi trạng thái."),
]


@pytest.mark.parametrize("engine", ["graph", "legacy"])
def test_deictic_detail_turn_keeps_entity_after_navigation(tmp_path, engine):
    client = FakeClient(_tables(), username="admin")
    svc = _service(tmp_path, DEICTIC_SCRIPT, engine=engine)
    tid = f"admin:deictic-{engine}"

    svc.ask(client, tid, "máy này hạn khi nào?", page="msm-machine-detail", machine_id=MID)
    if engine == "graph":
        st = _values(svc, tid)
        assert MID in st["entities"] and MID in st["chat_entities"]
    else:
        ag = svc._agents[tid]
        assert MID in ag.entities and MID in ag.chat_entities

    out = svc.ask(client, tid, "sửa nó sang Broken", page="home")
    if engine == "graph":
        st = _values(svc, tid)
        assert MID in st["entities"] and MID in st["chat_entities"]
    else:
        ag = svc._agents[tid]
        assert MID in ag.entities and MID in ag.chat_entities
    assert out["pending_ids"]


@pytest.mark.parametrize("engine", ["graph", "legacy"])
def test_unrelated_detail_turn_scrubs_screen_entity_on_navigation(tmp_path, engine):
    script = [_answer("Bạn mở menu tài khoản ở góc trên bên phải rồi chọn Đăng xuất."),
              _answer("Chào bạn.")]
    client = FakeClient(_tables(), username="admin")
    svc = _service(tmp_path, script, engine=engine)
    tid = f"admin:unrelated-{engine}"

    svc.ask(client, tid, "chỉ mình cách đăng xuất", page="msm-machine-detail", machine_id=MID)
    if engine == "graph":
        st = _values(svc, tid)
        assert st["chat_entities"] == []
    else:
        assert svc._agents[tid].chat_entities == []

    svc.ask(client, tid, "chào bạn", page="home")
    if engine == "graph":
        assert MID not in _values(svc, tid)["entities"]
    else:
        assert MID not in svc._agents[tid].entities


def test_legacy_ask_sanitizes_screen_params(tmp_path):
    made = []
    svc = _service(tmp_path, [_answer("Chào bạn.")], engine="legacy", made=made)
    client = FakeClient(_tables(), username="admin")
    out = svc.ask(client, "admin:sanitize", "Xin chào", page="p\n", machine_id="M1]\ninject")
    assert out["answer"] == "Chào bạn."
    assert not made[0].calls[0]["messages"][-1]["content"].startswith("[Màn hình hiện tại:")
    assert svc._agents["admin:sanitize"].screen_entity is None


def test_rename_thread(tmp_path):
    svc = _service(tmp_path, [])
    tid = svc.create_thread("admin", "Old title")
    assert svc.list_threads("admin")[0]["title"] == "Old title"

    svc.rename_thread(tid, "New title")
    assert svc.list_threads("admin")[0]["title"] == "New title"

    with pytest.raises(KeyError):
        svc.rename_thread("admin:nonexistent", "Title")

    with pytest.raises(ValueError):
        svc.rename_thread(tid, "")

    with pytest.raises(ValueError):
        svc.rename_thread(tid, "   ")

    with pytest.raises(ValueError):
        svc.rename_thread(tid, "a" * 61)


def test_delete_thread(tmp_path):
    client = FakeClient(_tables(), username="admin")
    svc = _service(tmp_path, [_answer("Trả lời")])
    tid = svc.create_thread("admin", "Thread to delete")
    tid_other = svc.create_thread("other_user", "Other thread")

    out = svc.ask(client, tid, "Xin chào")
    mid = out["message_id"]
    svc.feedback("admin", tid, mid, 1, comment="Tốt")

    # Verify state exists
    assert svc._saver is not None
    assert list(svc._saver.list(svc._cfg(tid)))
    assert tid in svc._slots
    assert len(svc.list_threads("admin")) == 1

    # Delete while locked raises ThreadBusy
    with svc._guard(tid):
        from domain.msm.service import ThreadBusy
        with pytest.raises(ThreadBusy):
            svc.delete_thread(tid)

    lock_was_held = []
    orig_delete_feedback = svc._feedback_store.delete_for_thread
    def checking_delete(thread_id):
        lock_was_held.append(svc._lock(thread_id).locked())
        return orig_delete_feedback(thread_id)
    svc._feedback_store.delete_for_thread = checking_delete

    # Delete thread succeeds (holding thread lock for whole operation)
    svc.delete_thread(tid)
    assert lock_was_held == [True]

    # Index row gone
    assert len(svc.list_threads("admin")) == 0
    with pytest.raises(KeyError):
        svc.get_thread(tid)

    # Checkpoint gone
    assert list(svc._saver.list(svc._cfg(tid))) == []

    # Agent cache dropped
    assert tid not in svc._slots
    assert tid not in svc._agents

    # Feedback gone
    assert not any(fb["thread_id"] == tid for fb in svc._feedback_store.all())

    # Second delete raises KeyError
    with pytest.raises(KeyError):
        svc.delete_thread(tid)

    # Other user thread untouched
    assert len(svc.list_threads("other_user")) == 1
    assert svc.get_thread(tid_other) is not None


