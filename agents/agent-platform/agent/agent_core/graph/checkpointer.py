"""SQLite checkpoint persistence for the generic graph engine."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

CHECKPOINT_FILE = "threads.sqlite"
SQLITE_TIMEOUT_S = 30


def init_checkpointer(db_path: Path | str) -> SqliteSaver:
    """Open (creating if needed) a SQLite checkpointer at ``db_path``."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False, timeout=SQLITE_TIMEOUT_S)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver
