"""SQLite store for per-thread context summary state, sharing threads.sqlite."""
from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS threads_ctx (
    thread_id TEXT PRIMARY KEY,
    ctx_start_id INTEGER NOT NULL DEFAULT 0,
    summary TEXT,
    summary_upto_id INTEGER NOT NULL DEFAULT 0
);
"""


class CtxStore:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30)
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def get(self, thread_id: str) -> tuple[int, str | None, int]:
        with self._lock:
            row = self._conn.execute(
                "SELECT ctx_start_id, summary, summary_upto_id FROM threads_ctx "
                "WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
        if row is None:
            return (0, None, 0)
        return (row[0], row[1], row[2])

    def set_summary(self, thread_id: str, summary: str, upto_id: int) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO threads_ctx (thread_id, summary, summary_upto_id) VALUES (?, ?, ?) "
                "ON CONFLICT(thread_id) DO UPDATE SET summary=excluded.summary, "
                "summary_upto_id=excluded.summary_upto_id",
                (thread_id, summary, upto_id),
            )
            self._conn.commit()
