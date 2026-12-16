"""Authoritative append-only conversation transcript store."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
import threading
from pathlib import Path

from . import config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    role TEXT NOT NULL,            -- 'user' | 'assistant'
    content TEXT NOT NULL,
    message_id TEXT,               -- assistant rows only; joins feedback.message_id
    steps_json TEXT                -- assistant rows only; JSON array of step labels
);
CREATE INDEX IF NOT EXISTS chat_messages_thread ON chat_messages (thread_id, id);
CREATE INDEX IF NOT EXISTS chat_messages_ts ON chat_messages (ts);
"""


def _filter_seed(seed: list[dict]) -> list[dict]:
    out: list[dict] = []
    i = 0
    n = len(seed)
    while i < n:
        row = seed[i]
        role = row.get("role")
        content = row.get("content") or ""
        if role == "user" and content.startswith("[form]"):
            i += 1
            if i < n and seed[i].get("role") == "assistant":
                i += 1
            continue
        out.append(row)
        i += 1
    return out


class TranscriptStore:
    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else config.AGENT_DB
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def has_rows(self, thread_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "SELECT 1 FROM chat_messages WHERE thread_id = ? LIMIT 1",
                (thread_id,),
            )
            return cur.fetchone() is not None

    def append_turn(
        self,
        thread_id: str,
        *,
        user_text: str,
        answer: str,
        message_id: str = "",
        steps: list[str] | None = None,
        ts: str | None = None,
        seed: list[dict] | None = None,
    ) -> None:
        if not answer:
            return

        now_ts = ts or dt.datetime.now().isoformat(timespec="seconds")

        with self._lock:
            try:
                # Seed prior history only if thread has no rows yet
                if seed:
                    cur = self._conn.execute(
                        "SELECT 1 FROM chat_messages WHERE thread_id = ? LIMIT 1",
                        (thread_id,),
                    )
                    if cur.fetchone() is None:
                        for s in _filter_seed(seed):
                            s_role = s.get("role", "")
                            s_content = s.get("content", "")
                            s_ts = s.get("ts") or now_ts
                            s_msg_id = s.get("message_id") if s_role == "assistant" else None
                            s_steps = s.get("steps") if s_role == "assistant" else None
                            s_steps_json = (
                                json.dumps(s_steps, ensure_ascii=False)
                                if s_steps is not None
                                else None
                            )
                            self._conn.execute(
                                "INSERT INTO chat_messages (thread_id, ts, role, content, message_id, steps_json) "
                                "VALUES (?, ?, ?, ?, ?, ?)",
                                (thread_id, s_ts, s_role, s_content, s_msg_id, s_steps_json),
                            )

                # Insert user row
                self._conn.execute(
                    "INSERT INTO chat_messages (thread_id, ts, role, content, message_id, steps_json) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (thread_id, now_ts, "user", user_text, None, None),
                )

                # Insert assistant row
                steps_json = (
                    json.dumps(steps, ensure_ascii=False)
                    if steps is not None
                    else None
                )
                self._conn.execute(
                    "INSERT INTO chat_messages (thread_id, ts, role, content, message_id, steps_json) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (thread_id, now_ts, "assistant", answer, message_id or None, steps_json),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def messages(self, thread_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, role, content, message_id, steps_json, ts FROM chat_messages "
                "WHERE thread_id = ? ORDER BY id ASC",
                (thread_id,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "role": r["role"],
                "content": r["content"],
                "message_id": r["message_id"],
                "steps": json.loads(r["steps_json"]) if r["steps_json"] is not None else None,
                "ts": r["ts"],
            }
            for r in rows
        ]

    def messages_tail(
        self, thread_id: str, after_id: int = 0, limit: int = 400
    ) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, role, content, message_id, steps_json, ts FROM chat_messages "
                "WHERE thread_id = ? AND id > ? ORDER BY id DESC LIMIT ?",
                (thread_id, after_id, limit),
            ).fetchall()
        out = [
            {
                "id": r["id"],
                "role": r["role"],
                "content": r["content"],
                "message_id": r["message_id"],
                "steps": json.loads(r["steps_json"]) if r["steps_json"] is not None else None,
                "ts": r["ts"],
            }
            for r in rows
        ]
        out.reverse()
        return out

    def delete_thread(self, thread_id: str) -> int:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM chat_messages WHERE thread_id = ?",
                (thread_id,),
            )
            self._conn.commit()
            return cur.rowcount

    def has_message(self, thread_id: str, message_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "SELECT 1 FROM chat_messages WHERE thread_id = ? AND message_id = ? LIMIT 1",
                (thread_id, message_id),
            )
            return cur.fetchone() is not None
