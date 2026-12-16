"""Tests for TranscriptStore (agent/agent_core/transcript.py)."""
import sqlite3
import tempfile
from pathlib import Path

import pytest

from agent_core.transcript import TranscriptStore


@pytest.fixture
def store(tmp_path):
    db_path = tmp_path / "threads.sqlite"
    return TranscriptStore(db_path)


def test_append_turn_writes_two_rows_in_order(store):
    store.append_turn(
        "t1",
        user_text="Xin chào",
        answer="Chào bạn, tôi có thể giúp gì?",
        message_id="msg-1",
        steps=["Step 1"],
    )
    msgs = store.messages("t1")
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"
    assert msgs[0]["content"] == "Xin chào"
    assert msgs[0]["message_id"] is None
    assert msgs[0]["steps"] is None

    assert msgs[1]["role"] == "assistant"
    assert msgs[1]["content"] == "Chào bạn, tôi có thể giúp gì?"
    assert msgs[1]["message_id"] == "msg-1"
    assert msgs[1]["steps"] == ["Step 1"]


def test_messages_returns_steps_and_message_id(store):
    store.append_turn(
        "t1",
        user_text="Kiểm tra máy",
        answer="Kết quả kiểm tra",
        message_id="m-123",
        steps=["Tra cứu máy May11", "Đọc hồ sơ"],
    )
    msgs = store.messages("t1")
    assistant = msgs[1]
    assert assistant["message_id"] == "m-123"
    assert assistant["steps"] == ["Tra cứu máy May11", "Đọc hồ sơ"]


def test_messages_returns_row_id(store):
    store.append_turn("t1", user_text="Q1", answer="A1")
    store.append_turn("t1", user_text="Q2", answer="A2")
    msgs = store.messages("t1")
    ids = [m["id"] for m in msgs]
    assert len(ids) == 4
    assert ids == sorted(ids)
    assert all(isinstance(i, int) for i in ids)


def test_messages_tail_returns_newest_rows_oldest_first(store):
    for i in range(1, 11):
        store.append_turn("t1", user_text=f"Q{i}", answer=f"A{i}")
    # 20 rows total (10 user, 10 assistant)
    tail = store.messages_tail("t1", limit=4)
    assert len(tail) == 4
    # newest 4 rows: Q9, A9, Q10, A10 returned oldest first
    assert [m["content"] for m in tail] == ["Q9", "A9", "Q10", "A10"]


def test_messages_tail_honours_limit_and_after_id(store):
    for i in range(1, 11):
        store.append_turn("t1", user_text=f"Q{i}", answer=f"A{i}")
    all_msgs = store.messages("t1")
    cutoff_id = all_msgs[11]["id"]  # after row 12 (Q6)
    tail = store.messages_tail("t1", after_id=cutoff_id, limit=4)
    # rows after Q6 are A6..A10 (8 rows). Newest 4 are Q9, A9, Q10, A10
    assert len(tail) == 4
    assert [m["content"] for m in tail] == ["Q9", "A9", "Q10", "A10"]

    # limit larger than remaining
    tail_all_after = store.messages_tail("t1", after_id=cutoff_id, limit=20)
    assert len(tail_all_after) == len(all_msgs) - 12
    assert tail_all_after[0]["id"] == all_msgs[12]["id"]


def test_empty_answer_writes_nothing(store):
    store.append_turn("t1", user_text="Hỏi bị ngắt", answer="")
    assert store.messages("t1") == []
    assert not store.has_rows("t1")


def test_seed_writes_prior_turns_only_when_empty(store):
    seed_history = [
        {"role": "user", "content": "Câu hỏi cũ 1"},
        {"role": "assistant", "content": "Trả lời cũ 1"},
        {"role": "user", "content": "Câu hỏi cũ 2"},
        {"role": "assistant", "content": "Trả lời cũ 2"},
    ]
    # First turn: seeds prior history
    store.append_turn("t1", user_text="Câu hỏi mới", answer="Trả lời mới", seed=seed_history)
    msgs = store.messages("t1")
    assert len(msgs) == 6
    assert [m["content"] for m in msgs] == [
        "Câu hỏi cũ 1",
        "Trả lời cũ 1",
        "Câu hỏi cũ 2",
        "Trả lời cũ 2",
        "Câu hỏi mới",
        "Trả lời mới",
    ]

    # Second turn with seed: must NOT re-seed because thread already has rows
    store.append_turn("t1", user_text="Câu hỏi 4", answer="Trả lời 4", seed=seed_history)
    msgs2 = store.messages("t1")
    assert len(msgs2) == 8
    assert msgs2[-2]["content"] == "Câu hỏi 4"
    assert msgs2[-1]["content"] == "Trả lời 4"


def test_delete_thread_removes_rows(store):
    store.append_turn("t1", user_text="Q1", answer="A1")
    store.append_turn("t2", user_text="Q2", answer="A2")
    assert store.has_rows("t1")
    assert store.has_rows("t2")

    deleted = store.delete_thread("t1")
    assert deleted == 2
    assert not store.has_rows("t1")
    assert store.messages("t1") == []
    assert store.has_rows("t2")
    assert len(store.messages("t2")) == 2


def test_has_message(store):
    store.append_turn("t1", user_text="Q1", answer="A1", message_id="mid-123")
    assert store.has_message("t1", "mid-123")
    assert not store.has_message("t1", "mid-nonexistent")
    assert not store.has_message("t2", "mid-123")



def test_append_turn_rolls_back_a_partial_turn(store):
    real = store._conn

    class FailOnAssistant:
        def execute(self, sql, params=()):
            if sql.lstrip().startswith("INSERT") and params[2] == "assistant":
                raise sqlite3.OperationalError("disk I/O error")
            return real.execute(sql, params)

        def __getattr__(self, name):
            return getattr(real, name)

    store._conn = FailOnAssistant()
    with pytest.raises(sqlite3.OperationalError):
        store.append_turn("t1", user_text="Câu 1", answer="Đáp 1")
    store._conn = real
    store.append_turn("t1", user_text="Câu 2", answer="Đáp 2")
    assert [(m["role"], m["content"]) for m in store.messages("t1")] == [
        ("user", "Câu 2"), ("assistant", "Đáp 2"),
    ]
