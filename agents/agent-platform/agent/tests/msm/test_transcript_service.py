"""Tests for AgentService transcript wiring (MSM domain)."""
import datetime as dt
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from conftest import MID, _tables
from fakes import FakeClient, FakeLLM
from domain.msm import config, rules
from domain.msm.service import AgentService

AUTH = {"Authorization": "Bearer tok-admin"}
AUTH_B = {"Authorization": "Bearer tok-018137"}


def _answer(content):
    return {"content": content, "tool_calls": []}


def _tool(cid, name, **args):
    import json
    return {
        "content": "",
        "tool_calls": [
            {
                "id": cid,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
            }
        ],
    }


def _factory(script):
    return lambda: FakeLLM(script)


def _service(tmp_path, script):
    return AgentService(
        engine="graph",
        db_path=tmp_path / "threads.sqlite",
        kb=object(),
        llm_factory=_factory(script),
    )


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    import sys
    apps_dir = Path(__file__).resolve().parents[2] / "apps" / "msm"
    if str(apps_dir) not in sys.path:
        sys.path.insert(0, str(apps_dir))
    import deps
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
        svc = AgentService(
            engine="graph",
            db_path=tmp_path / "threads.sqlite",
            kb=object(),
            llm_factory=_factory(script),
        )
        monkeypatch.setattr(deps, "SVC", svc)
        return svc

    return SimpleNamespace(client=TestClient(server.app), use=use, clients=clients)


def test_ask_stores_full_answer_while_history_stays_compacted(tmp_path):
    long_answer = (
        "Dòng 1: Kết quả kiểm tra thiết bị.\n"
        "Dòng 2: Chi tiết thông số rất dài " + ("x" * 250) + "\n"
        "Dòng 3: Kết luận kiểm tra hoàn tất."
    )
    script = [_answer(long_answer)]
    svc = _service(tmp_path, script)
    client = FakeClient(_tables(), username="admin")
    tid = "admin:t-ask"

    out = svc.ask(client, tid, "Kiểm tra máy")
    assert out["answer"] == long_answer

    t = svc.get_thread(tid)
    last_msg = t["messages"][-1]
    assert last_msg["role"] == "assistant"
    assert last_msg["content"] == long_answer

    state = svc._graph.get_state(svc._cfg(tid)).values
    history_last = state["history"][-1]["content"]
    assert history_last != long_answer
    assert len(history_last) <= 240
    assert "\n" not in history_last


def test_stream_stores_one_turn_even_if_reader_stops(tmp_path):
    multi_line_answer = "Dòng 1: Đang tra cứu.\nDòng 2: Chi tiết thiết bị.\nDòng 3: Xong."
    script = [
        _tool("c1", "get_machine_detail", machine_id=MID),
        _answer(multi_line_answer),
    ]
    svc = _service(tmp_path, script)
    client = FakeClient(_tables(), username="admin")
    tid = "admin:t-stream"

    stream = svc.ask_stream(client, tid, "Tra cứu máy AGENT-T01")
    # Consume exactly one event and stop reading
    first_event = next(stream)
    assert first_event is not None
    # Wait for the background worker to finish the turn
    deadline = time.time() + 3.0
    while time.time() < deadline:
        if svc._transcript.has_rows(tid):
            msgs = svc._transcript.messages(tid)
            if len(msgs) >= 2:
                break
        time.sleep(0.05)

    msgs = svc._transcript.messages(tid)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user" and msgs[0]["content"] == "Tra cứu máy AGENT-T01"
    assert msgs[1]["role"] == "assistant" and msgs[1]["content"] == multi_line_answer


def test_confirm_appends_turn(tmp_path):
    script = [
        _tool("c1", "get_machine_detail", machine_id=MID),
        _tool(
            "c2",
            "propose_record_calibration",
            machine_id=MID,
            calibration_unit="VMI",
            calibration_date="2026-11-15",
        ),
        _answer("Đã soạn thao tác nhập hiệu chuẩn."),
        _answer("Đã nhập hiệu chuẩn thành công cho AGENT-T01."),
    ]
    svc = _service(tmp_path, script)
    client = FakeClient(_tables(), username="admin")
    tid = "admin:t-confirm"

    out = svc.ask(client, tid, "Nhập hiệu chuẩn cho AGENT-T01")
    aid = out["pending_ids"][0]
    res = svc.confirm(client, tid, aid)
    assert res is not None and res["result"]["ok"] is True

    msgs = svc.get_thread(tid)["messages"]
    assert len(msgs) == 4
    confirm_user = msgs[-2]
    confirm_asst = msgs[-1]

    assert confirm_user["role"] == "user"
    assert confirm_user["content"] == "Xác nhận thao tác"
    assert confirm_user["message_id"] is None
    assert confirm_user["steps"] is None

    assert confirm_asst["role"] == "assistant"
    assert confirm_asst["content"] == "Đã nhập hiệu chuẩn thành công cho AGENT-T01."
    assert confirm_asst["message_id"] is not None and len(confirm_asst["message_id"]) == 32
    assert confirm_asst["steps"] is None


def test_first_turn_seeds_existing_history(tmp_path):
    svc = _service(tmp_path, [_answer("Trả lời câu hỏi mới")])
    client = FakeClient(_tables(), username="admin")
    tid = "admin:t-seed"

    # Thread has prior history in graph checkpoints, but transcript has no rows yet
    cfg = svc._cfg(tid)
    prior_history = [
        {"role": "user", "content": "Câu hỏi cũ 1"},
        {"role": "assistant", "content": "Trả lời cũ 1"},
    ]
    svc._graph.update_state(cfg, {"history": prior_history}, as_node="answer")
    svc._upsert_thread(tid, "Câu hỏi cũ 1")
    assert not svc._transcript.has_rows(tid)

    # First turn on existing thread
    svc.ask(client, tid, "Câu hỏi mới")

    msgs = svc.get_thread(tid)["messages"]
    assert len(msgs) == 4
    assert [m["content"] for m in msgs] == [
        "Câu hỏi cũ 1",
        "Trả lời cũ 1",
        "Câu hỏi mới",
        "Trả lời câu hỏi mới",
    ]


def test_first_turn_after_idle_reset_still_seeds_history(tmp_path):
    svc = _service(tmp_path, [_answer("Trả lời sau idle")])
    client = FakeClient(_tables(), username="admin")
    tid = "admin:t-idle-seed"

    cfg = svc._cfg(tid)
    prior_history = [
        {"role": "user", "content": "Câu hỏi trước idle"},
        {"role": "assistant", "content": "Trả lời trước idle"},
    ]
    svc._graph.update_state(cfg, {"history": prior_history}, as_node="answer")
    svc._upsert_thread(tid, "Câu hỏi trước idle")
    assert not svc._transcript.has_rows(tid)

    # Make thread idle > 30 minutes
    stale_ts = (rules.now() - dt.timedelta(minutes=35)).isoformat(timespec="seconds")
    with svc._index_lock:
        svc._index.execute(
            "UPDATE threads_index SET updated_at=? WHERE thread_id=?",
            (stale_ts, tid),
        )
        svc._index.commit()

    # First turn after idle: idle reset clears history, but pre-turn history is still seeded
    svc.ask(client, tid, "Câu hỏi sau idle")

    msgs = svc.get_thread(tid)["messages"]
    assert len(msgs) == 4
    assert msgs[0]["content"] == "Câu hỏi trước idle"
    assert msgs[1]["content"] == "Trả lời trước idle"
    assert msgs[2]["content"] == "Câu hỏi sau idle"
    assert msgs[3]["content"] == "Trả lời sau idle"


def test_seed_skips_form_rows(tmp_path):
    svc = _service(tmp_path, [_answer("Trả lời câu hỏi mới")])
    client = FakeClient(_tables(), username="admin")
    tid = "admin:t-skip-form"

    cfg = svc._cfg(tid)
    prior_history = [
        {"role": "user", "content": "Hỏi thông thường"},
        {"role": "assistant", "content": "Đáp thông thường"},
        {"role": "user", "content": "[form] Tạo phiếu hiệu chuẩn"},
        {"role": "assistant", "content": "Đã soạn phiếu"},
        {"role": "user", "content": "Hỏi thêm"},
        {"role": "assistant", "content": "Đáp thêm"},
    ]
    svc._graph.update_state(cfg, {"history": prior_history}, as_node="answer")
    svc._upsert_thread(tid, "Hỏi thông thường")
    assert not svc._transcript.has_rows(tid)

    svc.ask(client, tid, "Câu mới")

    msgs = svc.get_thread(tid)["messages"]
    contents = [m["content"] for m in msgs]
    assert "[form] Tạo phiếu hiệu chuẩn" not in contents
    assert "Đã soạn phiếu" not in contents
    assert contents == [
        "Hỏi thông thường",
        "Đáp thông thường",
        "Hỏi thêm",
        "Đáp thêm",
        "Câu mới",
        "Trả lời câu hỏi mới",
    ]


def test_get_thread_falls_back_to_history_for_untouched_thread(tmp_path):
    svc = _service(tmp_path, [])
    tid = "admin:t-untouched"

    cfg = svc._cfg(tid)
    prior_history = [
        {"role": "user", "content": "Hỏi lúc xưa"},
        {"role": "assistant", "content": "Đáp lúc xưa"},
    ]
    svc._graph.update_state(cfg, {"history": prior_history}, as_node="answer")
    svc._upsert_thread(tid, "Hỏi lúc xưa")
    assert not svc._transcript.has_rows(tid)

    t = svc.get_thread(tid)
    assert len(t["messages"]) == 2
    assert t["messages"][0]["content"] == "Hỏi lúc xưa"
    assert t["messages"][1]["content"] == "Đáp lúc xưa"


def test_reset_keeps_transcript(tmp_path):
    svc = _service(tmp_path, [_answer("Câu trả lời 1")])
    client = FakeClient(_tables(), username="admin")
    tid = "admin:t-reset"

    svc.ask(client, tid, "Câu hỏi 1")
    assert svc._transcript.has_rows(tid)

    # Calling reset
    svc.reset(tid)

    # Graph working memory is cleared
    state = svc._graph.get_state(svc._cfg(tid)).values
    assert state["history"] == []

    # But transcript is retained in get_thread
    t = svc.get_thread(tid)
    assert len(t["messages"]) == 2
    assert t["messages"][0]["content"] == "Câu hỏi 1"
    assert t["messages"][1]["content"] == "Câu trả lời 1"


def test_idle_reset_keeps_transcript(tmp_path):
    svc = _service(tmp_path, [_answer("Câu trả lời 1")])
    client = FakeClient(_tables(), username="admin")
    tid = "admin:t-idle-keep"

    svc.ask(client, tid, "Câu hỏi 1")
    assert svc._transcript.has_rows(tid)

    # Backdate to idle > 30 min
    stale_ts = (rules.now() - dt.timedelta(minutes=35)).isoformat(timespec="seconds")
    with svc._index_lock:
        svc._index.execute(
            "UPDATE threads_index SET updated_at=? WHERE thread_id=?",
            (stale_ts, tid),
        )
        svc._index.commit()

    svc._expire_if_stale(tid)

    state = svc._graph.get_state(svc._cfg(tid)).values
    assert state["history"] == []

    t = svc.get_thread(tid)
    assert len(t["messages"]) == 2
    assert t["messages"][0]["content"] == "Câu hỏi 1"
    assert t["messages"][1]["content"] == "Câu trả lời 1"


def test_delete_thread_removes_transcript_and_rows_are_not_readable(tmp_path):
    svc = _service(tmp_path, [_answer("Câu trả lời 1")])
    client = FakeClient(_tables(), username="admin")
    tid = "admin:t-delete"

    svc.ask(client, tid, "Câu hỏi 1")
    assert svc._transcript.has_rows(tid)

    svc.delete_thread(tid)
    assert not svc._transcript.has_rows(tid)

    with pytest.raises(KeyError):
        svc.get_thread(tid)


def test_other_user_get_thread_still_404(env):
    script = [_answer("Chi tiết máy May11")]
    env.use(script)

    # Create thread by user admin
    r_create = env.client.post("/agent/v1/threads", json={"title": "Hội thoại admin"}, headers=AUTH)
    assert r_create.status_code == 200
    tid = r_create.json()["thread_id"]

    # Send message as user admin
    r_ask = env.client.post(
        f"/agent/v1/threads/{tid}/messages",
        json={"message": "Xem máy May11"},
        headers=AUTH,
    )
    assert r_ask.status_code == 200

    # User admin reads thread
    r_get_a = env.client.get(f"/agent/v1/threads/{tid}", headers=AUTH)
    assert r_get_a.status_code == 200
    assert r_get_a.json()["messages"][-1]["content"] == "Chi tiết máy May11"

    # User 018137 tries to read admin's thread -> 404
    r_get_b = env.client.get(f"/agent/v1/threads/{tid}", headers=AUTH_B)
    assert r_get_b.status_code == 404
