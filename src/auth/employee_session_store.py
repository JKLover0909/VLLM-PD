"""Standalone persistent sessions; callers must revalidate employee access on use.

This module does not authenticate passwords, set cookies, or choose a database
location. Callers must secure the database directory and transport credentials
using HTTPS with appropriately configured cookies.
"""

from contextlib import closing
from dataclasses import dataclass, field
import hashlib
import hmac
import math
from pathlib import Path
import secrets
import sqlite3
import time
from typing import Callable, Optional, Union


@dataclass(frozen=True)
class IssuedSession:
    token: str = field(repr=False)
    csrf_token: str = field(repr=False)
    expires_at: float


@dataclass(frozen=True)
class EmployeeSession:
    employee_id: str
    expires_at: float


def _digest(token: object) -> Optional[str]:
    # Reject malformed/unbounded input before hashing. Generated tokens use the
    # URL-safe alphabet and are 43 characters (32 random bytes).
    if not isinstance(token, str) or len(token) != 43:
        return None
    if any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_" for c in token):
        return None
    return hashlib.sha256(token.encode("ascii")).hexdigest()


class EmployeeSessionStore:
    """SQLite-backed store with no process-local session state.

    ``revalidate`` is required for every read and CSRF check. It must return
    True only while the employee is still authorized; errors fail closed.
    This includes password-change/revocation policy owned by the caller.
    """

    def __init__(self, database: Union[str, Path], *, clock: Callable[[], float] = time.time):
        self._database = str(database)
        if self._database == ":memory:":
            raise ValueError("a persistent database path is required")
        self._clock = clock
        with closing(self._connect()) as conn, conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS employee_sessions (
                token_hash TEXT PRIMARY KEY,
                csrf_hash TEXT NOT NULL,
                employee_id TEXT NOT NULL,
                expires_at REAL NOT NULL
            )""")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._database, timeout=5)

    def create(self, employee_id: str, *, ttl_seconds: float) -> IssuedSession:
        if not isinstance(employee_id, str) or not employee_id.strip():
            raise ValueError("employee_id must not be empty")
        if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, (int, float)) or not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be finite and positive")
        expires_at = self._clock() + ttl_seconds
        if not math.isfinite(expires_at):
            raise ValueError("expiry must be finite")
        token = secrets.token_urlsafe(32)
        csrf_token = secrets.token_urlsafe(32)
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO employee_sessions VALUES (?, ?, ?, ?)",
                (_digest(token), _digest(csrf_token), employee_id, expires_at),
            )
        return IssuedSession(token=token, csrf_token=csrf_token, expires_at=expires_at)

    def _lookup(self, token: object, revalidate: Callable[[str], bool]):
        token_hash = _digest(token)
        if token_hash is None:
            return None
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT employee_id, expires_at, csrf_hash FROM employee_sessions "
                "WHERE token_hash = ? AND expires_at > ?",
                (token_hash, self._clock()),
            ).fetchone()
            if row is None:
                return None
            try:
                if revalidate(row[0]) is not True:
                    return None
            except Exception:
                return None
            # Re-read after external revalidation to notice concurrent revocation
            # or expiry before granting access.
            return conn.execute(
                "SELECT employee_id, expires_at, csrf_hash FROM employee_sessions "
                "WHERE token_hash = ? AND expires_at > ? AND employee_id = ? AND csrf_hash = ?",
                (token_hash, self._clock(), row[0], row[2]),
            ).fetchone()

    def get(self, token: str, *, revalidate: Callable[[str], bool]) -> Optional[EmployeeSession]:
        row = self._lookup(token, revalidate)
        return EmployeeSession(row[0], row[1]) if row else None

    def validate_csrf(self, token: str, csrf_token: str, *, revalidate: Callable[[str], bool]) -> bool:
        csrf_hash = _digest(csrf_token)
        if csrf_hash is None:
            return False
        row = self._lookup(token, revalidate)
        return row is not None and hmac.compare_digest(row[2], csrf_hash)

    def rotate_csrf(self, token: str, *, revalidate: Callable[[str], bool]) -> Optional[str]:
        row = self._lookup(token, revalidate)
        token_hash = _digest(token)
        if row is None or token_hash is None:
            return None
        csrf = secrets.token_urlsafe(32)
        with closing(self._connect()) as conn, conn:
            updated = conn.execute(
                "UPDATE employee_sessions SET csrf_hash = ? WHERE token_hash = ? "
                "AND expires_at > ? AND csrf_hash = ?",
                (_digest(csrf), token_hash, self._clock(), row[2]),
            ).rowcount
        return csrf if updated == 1 else None

    def revoke(self, token: str) -> bool:
        token_hash = _digest(token)
        if token_hash is None:
            return False
        with closing(self._connect()) as conn, conn:
            return conn.execute("DELETE FROM employee_sessions WHERE token_hash = ?", (token_hash,)).rowcount > 0

    def retain_current(self, connection, employee_id: str, token: str) -> bool:
        token_hash = _digest(token)
        if not token_hash or not connection.execute(
            "SELECT 1 FROM employee_sessions WHERE employee_id=? AND token_hash=? AND expires_at>?",
            (employee_id, token_hash, self._clock()),
        ).fetchone():
            return False
        connection.execute("DELETE FROM employee_sessions WHERE employee_id=? AND token_hash<>?",
                           (employee_id, token_hash))
        return True

    def active_counts(self) -> list[tuple[str, int, float]]:
        """Aggregate live sessions without exposing any token or digest."""
        with closing(self._connect()) as conn:
            return conn.execute(
                "SELECT employee_id, COUNT(*), MAX(expires_at) FROM employee_sessions "
                "WHERE expires_at>? GROUP BY employee_id ORDER BY 3 DESC LIMIT 500",
                (self._clock(),),
            ).fetchall()

    def revoke_for_employee(self, employee_id: str) -> int:
        if not isinstance(employee_id, str) or not employee_id.strip():
            return 0
        with closing(self._connect()) as conn, conn:
            return conn.execute(
                "DELETE FROM employee_sessions WHERE employee_id = ?",
                (employee_id,),
            ).rowcount
