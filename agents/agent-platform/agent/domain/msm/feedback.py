"""Kho góp ý thích/không thích — SQLite riêng (`agent/data/msm/feedback.sqlite`), không dùng bảng của Chainlit."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from . import config, rules

FIELDS = ("id", "ts", "username", "thread_id", "message_id", "score", "comment",
          "question", "answer", "tool_calls_json")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    username TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    score INTEGER NOT NULL,
    comment TEXT,
    question TEXT,
    answer TEXT,
    tool_calls_json TEXT
)
"""


class FeedbackStore:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path is not None else config.DATA_DIR / "feedback.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute(_SCHEMA)
            self._conn.commit()

    def add(self, **row) -> int:
        tool_calls = row.get("tool_calls")
        if tool_calls is None:
            tool_calls_json = row.get("tool_calls_json") or "[]"
        elif isinstance(tool_calls, str):
            tool_calls_json = tool_calls
        else:
            tool_calls_json = json.dumps(tool_calls, ensure_ascii=False, default=str)
        values = (row.get("ts") or rules.now().isoformat(timespec="seconds"),
                  row.get("username", ""), row.get("thread_id", ""), row.get("message_id", ""),
                  int(row.get("score") or 0), row.get("comment"), row.get("question", ""),
                  row.get("answer", ""), tool_calls_json)
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO feedback (ts, username, thread_id, message_id, score, comment, question, answer,"
                " tool_calls_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", values)
            self._conn.commit()
            return int(cur.lastrowid)

    def all(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, ts, username, thread_id, message_id, score, comment, question, answer,"
                " tool_calls_json FROM feedback ORDER BY id").fetchall()
        return [dict(r) for r in rows]

    def delete_for_thread(self, thread_id: str) -> int:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM feedback WHERE thread_id = ?", (thread_id,)
            )
            self._conn.commit()
            return cur.rowcount

