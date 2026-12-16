"""Data layer Chainlit SQLite — tạo schema và DB trong data_dir (không mạng)."""
import asyncio
import sqlite3
import sys
from pathlib import Path

import pytest

_AGENT = Path(__file__).resolve().parents[2]
if str(_AGENT) not in sys.path:
    sys.path.insert(0, str(_AGENT))

from apps._shared import chainlit_store  # noqa: E402
from chainlit.types import Feedback  # noqa: E402

# Chainlit kéo traceloop, dùng API Pydantic cũ — không phải cảnh báo của repo.
pytestmark = pytest.mark.filterwarnings("ignore:Support for class-based `config` is deprecated")


def test_ensure_sqlite_schema_creates_all_tables(tmp_path):
    db = tmp_path / "chainlit.sqlite"
    chainlit_store.ensure_sqlite_schema("sqlite+aiosqlite:///" + str(db))

    with sqlite3.connect(db) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"users", "threads", "steps", "elements", "feedbacks"} <= tables


def test_build_data_layer_uses_data_dir_and_requires_greenlet(tmp_path):
    layer = chainlit_store.build_data_layer(data_dir=tmp_path)

    assert layer.__class__.__name__ == "SQLAlchemyDataLayer"
    assert (tmp_path / "chainlit.sqlite").exists()
    assert layer.storage_provider is not None
    assert layer.storage_provider.base_dir == tmp_path / "files"


def test_local_storage_client_crud(tmp_path):
    client = chainlit_store.LocalStorageClient(tmp_path / "files")
    # 1. upload
    res = asyncio.run(client.upload_file("user1/test.txt", "hello world", mime="text/plain"))
    assert res["object_key"] == "user1/test.txt"
    target = tmp_path / "files" / "user1" / "test.txt"
    assert target.read_text() == "hello world"

    # 2. get_read_url
    url = asyncio.run(client.get_read_url("user1/test.txt"))
    assert url == str(target)

    # 3. delete
    assert asyncio.run(client.delete_file("user1/test.txt")) is True
    assert not target.exists()


def test_feedback_upsert_matches_chainlit_columns(tmp_path):
    """Chainlit 2.12 ghi cả cột threadId; thiếu cột → upsert lỗi và on_feedback không bao giờ chạy."""
    from dataclasses import fields

    db = tmp_path / "chainlit.sqlite"
    chainlit_store.ensure_sqlite_schema("sqlite+aiosqlite:///" + str(db))
    with sqlite3.connect(db) as conn:
        cols = {r[1] for r in conn.execute('PRAGMA table_info("feedbacks")')}
    assert {f.name for f in fields(Feedback)} <= cols

    layer = chainlit_store.build_data_layer(data_dir=tmp_path)
    fid = asyncio.run(layer.upsert_feedback(Feedback(forId="m1", value=0, threadId="t1", comment="x")))
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT forId, value, threadId FROM feedbacks WHERE id=?", (fid,)).fetchone() == ("m1", 0, "t1")


def test_old_feedbacks_table_gets_threadid_column(tmp_path):
    db = tmp_path / "chainlit.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE feedbacks ("id" TEXT PRIMARY KEY, "forId" TEXT, "value" INTEGER, "comment" TEXT)')
    chainlit_store.ensure_sqlite_schema("sqlite+aiosqlite:///" + str(db))
    with sqlite3.connect(db) as conn:
        assert "threadId" in {r[1] for r in conn.execute('PRAGMA table_info("feedbacks")')}


def test_legacy_abnormal_db_upgrades_in_place(tmp_path):
    db = tmp_path / "chainlit.sqlite"
    con = sqlite3.connect(db)  # create pre-union abnormal feedbacks: forId NOT NULL, no threadId
    con.execute('CREATE TABLE feedbacks (id TEXT PRIMARY KEY, "forId" TEXT NOT NULL, value INTEGER NOT NULL, comment TEXT)')
    con.commit()
    con.close()
    layer = chainlit_store.build_data_layer(data_dir=tmp_path)
    assert layer is not None
    con = sqlite3.connect(db)
    cols = [r[1] for r in con.execute("PRAGMA table_info(feedbacks)")]
    assert "threadId" in cols
    con.close()
