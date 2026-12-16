"""Test AbnormalService: TranscriptStore, SqliteSaver checkpointer và xoá sạch khi delete_thread."""
import sqlite3

from domain.abnormal.service import AbnormalService


class _FakeLLM:
    def chat(self, messages, tools=None):
        return {"content": "Trả lời xong.", "tool_calls": []}


class _FakeClient:
    username = "u1"
    token = "tok1"


def test_delete_thread_cleans_transcript_and_checkpoints(tmp_path):
    db = tmp_path / "threads.sqlite"
    svc = AbnormalService(db_path=db, llm=_FakeLLM())
    tid = svc.create_thread("u1", "Test")
    svc.ask(_FakeClient(), tid, "xin chào")

    with sqlite3.connect(str(db)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM chat_messages WHERE thread_id = ?", (tid,)).fetchone()[0] == 2

    svc.delete_thread(tid)
    with sqlite3.connect(str(db)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM chat_messages WHERE thread_id = ?", (tid,)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM checkpoints WHERE thread_id = ?", (tid,)).fetchone()[0] == 0
