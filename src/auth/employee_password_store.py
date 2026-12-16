"""Password activation storage; not an authentication endpoint.

Callers must independently verify the email-to-employee mapping, enforce rate
limits and restrict the activation flow before using this store.
"""
from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
from pathlib import Path

_ITERATIONS = 600_000
_MIN_PASSWORD_LENGTH = 12


class EmployeePasswordStore:
    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS employee_passwords (
                    email TEXT PRIMARY KEY COLLATE NOCASE,
                    employee_id TEXT NOT NULL UNIQUE,
                    salt BLOB NOT NULL,
                    password_hash BLOB NOT NULL,
                    iterations INTEGER NOT NULL
                )"""
            )
            columns = {
                row[1] for row in connection.execute(
                    "PRAGMA table_info(employee_passwords)"
                )
            }
            if "must_change" not in columns:
                connection.execute(
                    "ALTER TABLE employee_passwords "
                    "ADD COLUMN must_change INTEGER NOT NULL DEFAULT 0"
                )
        self.db_path.chmod(0o600)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=5)

    @staticmethod
    def _hash(password: str, salt: bytes, iterations: int) -> bytes:
        return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)

    def provision(self, email: str, employee_id: str) -> bool:
        """Create an account whose first password is the employee ID.

        The account is flagged must_change, so it cannot sign in until the
        owner has replaced the initial password.
        """
        if not re.fullmatch(r"[0-9]{6}", employee_id) or employee_id == "000000":
            return False
        normalized_email = email.strip().casefold()
        if not normalized_email:
            return False
        salt = secrets.token_bytes(16)
        digest = self._hash(employee_id, salt, _ITERATIONS)
        try:
            with self._connect() as connection:
                connection.execute(
                    "INSERT INTO employee_passwords "
                    "(email, employee_id, salt, password_hash, iterations, must_change) "
                    "VALUES (?, ?, ?, ?, ?, 1)",
                    (normalized_email, employee_id, salt, digest, _ITERATIONS),
                )
        except sqlite3.IntegrityError:
            return False
        return True

    def must_change(self, email: str) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT must_change FROM employee_passwords WHERE email = ?",
                (email.strip().casefold(),),
            ).fetchone()
        return bool(row and row[0])

    def activate(self, email: str, employee_id: str, initial_password: str, new_password: str) -> bool:
        """Set the first real password, proving knowledge of the employee ID."""
        if not _MIN_PASSWORD_LENGTH <= len(new_password) <= 256:
            raise ValueError("Invalid password length")
        if not re.fullmatch(r"[0-9]{6}", employee_id) or employee_id == "000000":
            return False
        if not hmac.compare_digest(initial_password.encode(), employee_id.encode()):
            return False
        normalized_email = email.strip().casefold()
        if not normalized_email:
            return False
        salt = secrets.token_bytes(16)
        digest = self._hash(new_password, salt, _ITERATIONS)
        try:
            connection = self._connect()
            try:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT employee_id, must_change FROM employee_passwords WHERE email = ?",
                    (normalized_email,),
                ).fetchone()
                if row is None:
                    connection.execute(
                        "INSERT INTO employee_passwords "
                        "(email, employee_id, salt, password_hash, iterations, must_change) "
                        "VALUES (?, ?, ?, ?, ?, 0)",
                        (normalized_email, employee_id, salt, digest, _ITERATIONS),
                    )
                elif row[1] and hmac.compare_digest(row[0], employee_id):
                    connection.execute(
                        "UPDATE employee_passwords SET salt=?, password_hash=?, "
                        "iterations=?, must_change=0 WHERE email=?",
                        (salt, digest, _ITERATIONS, normalized_email),
                    )
                else:
                    connection.execute("ROLLBACK")
                    return False
                connection.execute("COMMIT")
            finally:
                connection.close()
        except sqlite3.IntegrityError:
            return False
        return True

    def reset_password(self, connection, email, employee_id, new_password):
        """Create or update a directory account and revoke sessions in the reset transaction."""
        if not _MIN_PASSWORD_LENGTH <= len(new_password) <= 256:
            return False
        salt = secrets.token_bytes(16)
        digest = self._hash(new_password, salt, _ITERATIONS)
        email = email.strip().casefold()
        row = connection.execute(
            "SELECT email, employee_id FROM employee_passwords WHERE email=? OR employee_id=?",
            (email, employee_id),
        ).fetchall()
        if any(item != (email, employee_id) for item in row):
            return False
        if row:
            connection.execute(
                "UPDATE employee_passwords SET salt=?, password_hash=?, iterations=?, "
                "must_change=0 WHERE email=? AND employee_id=?",
                (salt, digest, _ITERATIONS, email, employee_id),
            )
        else:
            connection.execute(
                "INSERT INTO employee_passwords "
                "(email, employee_id, salt, password_hash, iterations, must_change) "
                "VALUES (?, ?, ?, ?, ?, 0)",
                (email, employee_id, salt, digest, _ITERATIONS),
            )
        connection.execute("DELETE FROM employee_sessions WHERE employee_id=?", (employee_id,))
        return True

    def status(self, email: str, employee_id: str) -> str:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT email, employee_id, must_change FROM employee_passwords "
                "WHERE email=? OR employee_id=?",
                (email.strip().casefold(), employee_id),
            ).fetchall()
        if not rows:
            return "missing"
        if len(rows) != 1 or rows[0][:2] != (email.strip().casefold(), employee_id):
            return "conflict"
        return "must_change" if rows[0][2] else "active"

    def change(self, email, employee_id, current, new_password, *, on_change):
        """Compare-and-swap so an older request cannot overwrite a concurrent reset."""
        if not _MIN_PASSWORD_LENGTH <= len(new_password) <= 256:
            return False
        with self._connect() as connection:
            row = connection.execute(
                "SELECT salt,password_hash,iterations FROM employee_passwords "
                "WHERE employee_id=? AND email=? AND must_change=0", (employee_id, email),
            ).fetchone()
        if not row or not hmac.compare_digest(self._hash(current, row[0], row[2]), row[1]):
            return False
        salt = secrets.token_bytes(16)
        digest = self._hash(new_password, salt, _ITERATIONS)
        with self._connect() as connection:
            changed = connection.execute(
                "UPDATE employee_passwords SET salt=?, password_hash=?, iterations=? "
                "WHERE email=? AND employee_id=? AND password_hash=? AND must_change=0",
                (salt, digest, _ITERATIONS, email, employee_id, row[1]),
            ).rowcount
            if not changed or not on_change(connection):
                connection.rollback()
                return False
            return True

    def email_for_employee(self, employee_id: str) -> str | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT email FROM employee_passwords WHERE employee_id = ?",
                (employee_id,),
            ).fetchone()
        return row[0] if row else None

    def verify(self, email: str, employee_id: str, password: str) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT employee_id, salt, password_hash, iterations "
                "FROM employee_passwords WHERE email = ?",
                (email.strip().casefold(),),
            ).fetchone()
        if row is None or not hmac.compare_digest(row[0], employee_id):
            return False
        return hmac.compare_digest(self._hash(password, row[1], row[3]), row[2])
