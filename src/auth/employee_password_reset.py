"""Isolated reset-code primitive; callers must provide identity lookup and throttling.

This module does not change passwords, send email itself, or expose an HTTP API.
Use a dedicated, persistent secret key and a protected SQLite database. A successful
consume burns the code; password updates must be coordinated by the integrating
application, which must also enforce per-client and global request rate limits.
"""

from contextlib import closing
import hashlib
import math
import hmac
import secrets
import sqlite3
import time


class ResetPendingError(RuntimeError):
    """Another request is in progress or superseded this one."""


class ResetDeliveryError(RuntimeError):
    """The mail provider did not accept the reset message."""


class PasswordResetService:
    """Issue six-digit codes and atomically consume them once per identity.

    ``sender(recipient, code)`` is injected. ``recipient=None`` represents an
    unknown or ineligible identity and follows the same persistent cooldown path.
    Request results do not disclose eligibility. Provider rejection is reported
    without exposing the address or provider error.
    """

    def __init__(self, db_path, key, sender, *, clock=time.time, ttl_seconds=600,
                 cooldown_seconds=60, max_attempts=5):
        if not isinstance(key, bytes) or len(key) < 32:
            raise ValueError("key must be at least 32 bytes")
        if ttl_seconds <= 0 or cooldown_seconds <= 0 or not isinstance(max_attempts, int) or isinstance(max_attempts, bool) or max_attempts <= 0:
            raise ValueError("invalid reset policy")
        self.db_path = str(db_path)
        self._key = key
        self._sender = sender
        self._clock = clock
        self.ttl_seconds = ttl_seconds
        self.cooldown_seconds = cooldown_seconds
        self.max_attempts = max_attempts
        with closing(self._connect()) as conn, conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS employee_password_reset (
                identity_hash BLOB PRIMARY KEY, code_hash BLOB,
                expires_at REAL NOT NULL, next_request_at REAL NOT NULL,
                attempts INTEGER NOT NULL, consumed INTEGER NOT NULL
            )""")
            # Separate, short-lived reservations: existing code rows need no migration.
            conn.execute("""CREATE TABLE IF NOT EXISTS employee_reset_pending (
                identity_hash BLOB PRIMARY KEY, reservation BLOB NOT NULL,
                deadline REAL NOT NULL)""")

    def _connect(self):
        return sqlite3.connect(self.db_path, timeout=10)

    def _digest(self, domain, value):
        return hmac.digest(self._key, domain + value, hashlib.sha256)

    def _identity(self, identity):
        if not isinstance(identity, str) or not identity:
            raise ValueError("identity must be a non-empty string")
        return self._digest(b"identity\0", identity.encode("utf-8"))

    def request(self, identity, recipient):
        return self.issue(identity, recipient)[0]

    def issue(self, identity, recipient):
        """Reserve without replacing a previous code; never hold a write lock during mail I/O."""
        key = self._identity(identity)
        reservation = secrets.token_bytes(16)
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            now = self._clock()
            conn.execute("DELETE FROM employee_reset_pending WHERE deadline <= ?", (now,))
            active = conn.execute("SELECT next_request_at, expires_at FROM employee_password_reset "
                                  "WHERE identity_hash=?", (key,)).fetchone()
            if active and active[0] > now:
                return math.ceil(active[0] - now), max(0, math.ceil(active[1] - now))
            inserted = conn.execute("INSERT OR IGNORE INTO employee_reset_pending VALUES (?, ?, ?)",
                                    (key, reservation, now + 120)).rowcount
            if not inserted:
                raise ResetPendingError
        code = f"{secrets.randbelow(1_000_000):06d}"
        digest = self._digest(b"code\0" + key, code.encode("ascii"))
        try:
            if recipient is not None:
                self._sender(recipient, code)
        except Exception as exc:
            with closing(self._connect()) as conn, conn:
                conn.execute("DELETE FROM employee_reset_pending WHERE identity_hash=? AND reservation=?",
                             (key, reservation))
            raise ResetDeliveryError from exc
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            now = self._clock()
            if not conn.execute("DELETE FROM employee_reset_pending WHERE identity_hash=? "
                                "AND reservation=? AND deadline>?", (key, reservation, now)).rowcount:
                raise ResetPendingError
            conn.execute("""INSERT OR REPLACE INTO employee_password_reset
                (identity_hash, code_hash, expires_at, next_request_at, attempts, consumed)
                VALUES (?, ?, ?, ?, 0, 0)""", (key, digest if recipient else None,
                                             now + self.ttl_seconds, now + self.cooldown_seconds))
        return self.cooldown_seconds, self.ttl_seconds

    def invalidate(self, connection, identity):
        key = self._identity(identity)
        connection.execute("DELETE FROM employee_reset_pending WHERE identity_hash=?", (key,))
        connection.execute("UPDATE employee_password_reset SET consumed=1, next_request_at=0 "
                           "WHERE identity_hash=?", (key,))

    def consume(self, identity, code, *, apply=None):
        """Return True only for a valid unused code; failed guesses are counted."""
        return self.check(identity, code, apply=apply) == "OK"

    def check(self, identity, code, *, apply=None):
        identity_hash = self._identity(identity)
        candidate = code if isinstance(code, str) else ""
        candidate_hash = self._digest(b"code\0" + identity_hash, candidate.encode("utf-8"))
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("""SELECT code_hash, expires_at, attempts, consumed
                FROM employee_password_reset WHERE identity_hash = ?""", (identity_hash,)).fetchone()
            if row is None or row[0] is None:
                return "INVALID"
            if row[3]:
                return "USED"
            if self._clock() >= row[1]:
                return "EXPIRED"
            if row[2] >= self.max_attempts:
                return "EXHAUSTED"
            valid = hmac.compare_digest(row[0], candidate_hash)
            if valid and apply is not None and not apply(conn):
                return "ACCOUNT"
            conn.execute("UPDATE employee_password_reset SET attempts=attempts+1, consumed=? "
                         "WHERE identity_hash=?", (int(valid), identity_hash))
            if valid:
                conn.execute("DELETE FROM employee_reset_pending WHERE identity_hash=?", (identity_hash,))
                return "OK"
            return "EXHAUSTED" if row[2] + 1 >= self.max_attempts else "INVALID"
