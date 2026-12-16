"""Minimal company-email account registration backed by a local SQLite file.

This MVP creates accounts only. It does not issue login sessions or replace the
existing guest / employee-code access gates.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

_EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
_PBKDF2_ITERATIONS = 310_000
_PASSWORD_MIN_LENGTH = 12


class AccountRegistrationIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str = Field(min_length=3, max_length=254)
    employee_id: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=_PASSWORD_MIN_LENGTH, max_length=256)
    password_confirm: str = Field(
        min_length=_PASSWORD_MIN_LENGTH,
        max_length=256,
    )

    @field_validator("email")
    @classmethod
    def validate_company_email(cls, value: str) -> str:
        email = value.strip().casefold()
        email_domain = email.rsplit("@", 1)[-1]
        if not _EMAIL_RE.fullmatch(email) or email_domain != "meiko.vn":
            raise ValueError("Email phải có đuôi @meiko.vn.")
        return email

    @field_validator("employee_id")
    @classmethod
    def normalize_employee_id(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Mã nhân viên không được để trống.")
        return value

    @model_validator(mode="after")
    def passwords_match(self) -> "AccountRegistrationIn":
        if not hmac.compare_digest(self.password.encode(), self.password_confirm.encode()):
            raise ValueError("Mật khẩu nhập lại không khớp.")
        return self


class AccountRegistrationOut(BaseModel):
    email: str
    employee_id: str
    created: bool = True


class AccountStore:
    """SQLite account store; raw passwords are never persisted."""

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()
        self._secure_file_permissions()

    def _secure_file_permissions(self) -> None:
        for path in (
            self.db_path,
            Path(f"{self.db_path}-wal"),
            Path(f"{self.db_path}-shm"),
        ):
            if path.exists():
                path.chmod(0o600)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=5.0)
        connection.row_factory = sqlite3.Row
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{self.db_path}{suffix}")
            if sidecar.exists():
                sidecar.chmod(0o600)
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS accounts (
                    account_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT NOT NULL COLLATE NOCASE UNIQUE,
                    employee_id TEXT NOT NULL,
                    password_salt BLOB NOT NULL,
                    password_hash BLOB NOT NULL,
                    password_iterations INTEGER NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_accounts_employee_id "
                "ON accounts(employee_id)"
            )

    @staticmethod
    def _hash_password(password: str, salt: bytes) -> bytes:
        return hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS
        )

    def create(self, email: str, employee_id: str, password: str) -> bool:
        salt = secrets.token_bytes(16)
        password_hash = self._hash_password(password, salt)
        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO accounts(
                        email, employee_id, password_salt, password_hash,
                        password_iterations
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        email,
                        employee_id,
                        salt,
                        password_hash,
                        _PBKDF2_ITERATIONS,
                    ),
                )
        except sqlite3.IntegrityError:
            return False
        return True

    def get_by_email(self, email: str) -> dict[str, Any] | None:
        """Return stored account fields for internal inspection only."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM accounts WHERE email = ?", (email,)
            ).fetchone()
        return dict(row) if row else None


def create_account_router(db_path: Path | str, *, employee_mode: bool = False) -> APIRouter:
    router = APIRouter(
        prefix="/auth",
        tags=["account-auth"],
    )
    store = AccountStore(db_path)
    router.account_store = store  # Used by app wiring and tests.

    if employee_mode:
        @router.post("/register", status_code=410)
        async def registration_replaced() -> None:
            raise HTTPException(410, detail={
                "code": "USE_EMPLOYEE_SIGN_IN",
                "message": "Dùng email công ty hoặc mã nhân viên để kích hoạt tài khoản.",
            })
        return router

    @router.post(
        "/register",
        response_model=AccountRegistrationOut,
        status_code=201,
    )
    async def register_account(
        payload: AccountRegistrationIn,
    ) -> AccountRegistrationOut:
        created = store.create(
            payload.email,
            payload.employee_id,
            payload.password,
        )
        if not created:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "ACCOUNT_EMAIL_EXISTS",
                    "message": "Email này đã được đăng ký.",
                },
            )
        return AccountRegistrationOut(
            email=payload.email,
            employee_id=payload.employee_id,
        )

    return router
