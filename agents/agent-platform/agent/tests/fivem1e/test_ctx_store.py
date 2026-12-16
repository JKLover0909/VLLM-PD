import sqlite3

from agent_core.transcript import TranscriptStore
from domain.fivem1e.ctx_store import CtxStore


def test_ctx_store_defaults_and_roundtrip(tmp_path):
    db = tmp_path / "threads.sqlite"
    store = CtxStore(db)
    assert store.get("u:1") == (0, None, 0)

    store.set_summary("u:1", "S1", 4)
    store.set_summary("u:1", "S2", 8)

    assert store.get("u:1") == (0, "S2", 8)
    assert store.get("u:2") == (0, None, 0)
    assert CtxStore(db).get("u:1") == (0, "S2", 8)


def test_ctx_store_shares_the_threads_file(tmp_path):
    db = tmp_path / "threads.sqlite"
    TranscriptStore(db).append_turn("u:1", user_text="q", answer="a")
    CtxStore(db).set_summary("u:1", "S", 2)

    names = {row[0] for row in sqlite3.connect(db).execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"chat_messages", "threads_ctx"} <= names


def test_memory_ctx_stores_are_isolated():
    first, second = CtxStore(":memory:"), CtxStore(":memory:")
    first.set_summary("u:1", "S", 2)
    assert second.get("u:1") == (0, None, 0)
