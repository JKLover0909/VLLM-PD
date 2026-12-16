"""Persistent owner binding for conversation/upload session IDs.

A session UUID is an identifier, not a credential. The first authenticated
touch claims it; every later request must come from the same owner. Guests
share the single owner "guest" because they have no identity.
"""
from __future__ import annotations

import hmac
import sqlite3
import time
from pathlib import Path


class SessionOwnerStore:
    def __init__(self, db_path: Path | str):
        if str(db_path) == ":memory:":
            raise ValueError("a persistent database path is required")
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS session_owners (
                    session_id TEXT PRIMARY KEY,
                    owner TEXT NOT NULL,
                    created_at REAL NOT NULL
                )"""
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=5, isolation_level=None)

    def authorize(self, session_id: str, owner: str) -> bool:
        """Claim an unowned session or confirm the caller already owns it."""
        if not session_id or not owner:
            return False
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT owner FROM session_owners WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                connection.execute(
                    "INSERT INTO session_owners VALUES (?, ?, ?)",
                    (session_id, owner, time.time()),
                )
                connection.execute("COMMIT")
                return True
            connection.execute("COMMIT")
            return hmac.compare_digest(row[0].encode(), owner.encode())
        except Exception:
            connection.execute("ROLLBACK")
            raise
        finally:
            connection.close()

    def release(self, session_id: str, owner: str) -> bool:
        """Forget a deleted session, only for its owner."""
        connection = self._connect()
        try:
            return connection.execute(
                "DELETE FROM session_owners WHERE session_id = ? AND owner = ?",
                (session_id, owner),
            ).rowcount > 0
        finally:
            connection.close()
