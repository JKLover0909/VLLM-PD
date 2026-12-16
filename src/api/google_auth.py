"""Google Workspace sign-in and server-side browser sessions.

Only Google ID-token authentication is handled here. Provider credentials never
leave Google Identity Services; OAuth access/refresh tokens are not requested.
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import re
import secrets
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

logger = logging.getLogger(__name__)
SESSION_COOKIE = "meibook_session"
GOOGLE_CSRF_COOKIE = "meibook_google_csrf"
GOOGLE_NONCE_COOKIE = "meibook_google_nonce"
PENDING_COOKIE = "meibook_google_pending"


class GoogleCredentialIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    credential: str = Field(default="", max_length=8192)
    nonce: str = Field(default="", max_length=128)
    g_csrf_token: str = Field(default="", max_length=128)


class EmployeeIdIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    employee_id: str = Field(min_length=6, max_length=6)

    @field_validator("employee_id")
    @classmethod
    def six_digits(cls, value: str) -> str:
        if not re.fullmatch(r"\d{6}", value):
            raise ValueError("employee ID must be six digits")
        return value


class GoogleAuthStore:
    """SQLite Google bindings and revocable, hash-only browser sessions."""

    def __init__(self, db_path: Path | str, session_ttl_hours: int = 12):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.session_ttl_seconds = max(1, min(int(session_ttl_hours), 24 * 30)) * 3600
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    @staticmethod
    def _hash(value: str) -> str:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    def _initialize(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS google_identities (
                    google_sub TEXT PRIMARY KEY,
                    email TEXT NOT NULL COLLATE NOCASE UNIQUE,
                    employee_id TEXT NOT NULL UNIQUE,
                    created_at INTEGER NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS google_pending (
                    token_hash TEXT PRIMARY KEY,
                    google_sub TEXT NOT NULL,
                    email TEXT NOT NULL COLLATE NOCASE,
                    expires_at INTEGER NOT NULL,
                    csrf_hash TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS google_sessions (
                    token_hash TEXT PRIMARY KEY,
                    google_sub TEXT NOT NULL,
                    email TEXT NOT NULL COLLATE NOCASE,
                    employee_id TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    expires_at INTEGER NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_google_sessions_expiry ON google_sessions(expires_at)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_google_pending_expiry ON google_pending(expires_at)")
            conn.commit()
        for path in (self.db_path, Path(f"{self.db_path}-wal"), Path(f"{self.db_path}-shm")):
            if path.exists():
                path.chmod(0o600)

    def identity_by_email(self, email: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM google_identities WHERE email=?", (email,)).fetchone()
        return dict(row) if row else None

    def identity_by_sub(self, sub: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM google_identities WHERE google_sub=?", (sub,)).fetchone()
        return dict(row) if row else None

    def identity_by_employee_id(self, employee_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM google_identities WHERE employee_id=?", (employee_id,)).fetchone()
        return dict(row) if row else None

    def bind_identity(self, sub: str, email: str, employee_id: str) -> bool:
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO google_identities(google_sub,email,employee_id,created_at) VALUES(?,?,?,?)",
                    (sub, email, employee_id, int(time.time())),
                )
                conn.commit()
            return True
        except sqlite3.IntegrityError:
            return False

    def create_pending(self, raw: str, sub: str, email: str, csrf: str) -> None:
        now = int(time.time())
        with self._connect() as conn:
            conn.execute("DELETE FROM google_pending WHERE expires_at<=?", (now,))
            conn.execute(
                "INSERT INTO google_pending(token_hash,google_sub,email,expires_at,csrf_hash) VALUES(?,?,?,?,?)",
                (self._hash(raw), sub, email, now + 600, self._hash(csrf)),
            )
            conn.commit()

    def get_pending(self, raw: str, csrf: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM google_pending WHERE token_hash=? AND expires_at>?",
                (self._hash(raw), int(time.time())),
            ).fetchone()
        if not row or not hmac.compare_digest(row["csrf_hash"], self._hash(csrf)):
            return None
        return dict(row)

    def consume_pending(self, raw: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM google_pending WHERE token_hash=?", (self._hash(raw),))
            conn.commit()

    def create_session(self, sub: str, email: str, employee_id: str) -> tuple[str, int]:
        raw = secrets.token_urlsafe(48)
        now = int(time.time())
        expires = now + self.session_ttl_seconds
        with self._connect() as conn:
            conn.execute("DELETE FROM google_sessions WHERE expires_at<=?", (now,))
            conn.execute(
                "INSERT INTO google_sessions(token_hash,google_sub,email,employee_id,created_at,expires_at) VALUES(?,?,?,?,?,?)",
                (self._hash(raw), sub, email, employee_id, now, expires),
            )
            conn.commit()
        return raw, expires

    def get_session(self, raw: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM google_sessions WHERE token_hash=? AND expires_at>?",
                (self._hash(raw), int(time.time())),
            ).fetchone()
        return dict(row) if row else None

    def revoke_session(self, raw: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM google_sessions WHERE token_hash=?", (self._hash(raw),))
            conn.commit()


def _email_is_allowed(email: str, domain: str) -> bool:
    normalized = str(email or "").strip().casefold()
    return bool(normalized and normalized.count("@") == 1 and normalized.rsplit("@", 1)[1] == domain)


def _verify_google_token(token: str, client_id: str) -> dict[str, Any]:
    from google.auth.transport import requests as google_requests
    from google.oauth2 import id_token
    claims = id_token.verify_oauth2_token(token, google_requests.Request(), client_id)
    if claims.get("aud") != client_id:
        raise ValueError("ID token audience mismatch")
    return claims


def create_google_auth_router(
    *, db_path: Path | str, client_id: str, allowed_domain: str,
    session_ttl_hours: int, directory: Any,
    verify_token: Callable[[str, str], dict[str, Any]] | None = None,
    rate_limiter: Callable[..., Any] | None = None,
    secure_cookie: bool = False,
) -> APIRouter:
    router = APIRouter(prefix="/auth/google", tags=["google-auth"])
    client_id = str(client_id or "").strip()
    domain = str(allowed_domain or "meiko.vn").strip().casefold().lstrip("@")
    store = GoogleAuthStore(db_path, session_ttl_hours)
    verifier = verify_token or _verify_google_token
    router.google_auth_store = store

    def enabled() -> None:
        if not client_id:
            raise HTTPException(status_code=503, detail={"code": "GOOGLE_AUTH_DISABLED"})

    async def rate_limit(request: Request) -> None:
        if rate_limiter:
            await rate_limiter(request, "google_auth", 20, 60)

    def csrf(request: Request, submitted: str) -> str:
        cookie = request.cookies.get(GOOGLE_CSRF_COOKIE, "")
        if not cookie or not submitted or not hmac.compare_digest(cookie, submitted):
            raise HTTPException(status_code=403, detail={"code": "GOOGLE_CSRF_INVALID"})
        return cookie

    def claims_for(credential: str, nonce: str, request: Request) -> tuple[str, str]:
        cookie_nonce = request.cookies.get(GOOGLE_NONCE_COOKIE, "")
        if not cookie_nonce or not hmac.compare_digest(cookie_nonce, nonce):
            raise HTTPException(status_code=403, detail={"code": "GOOGLE_NONCE_INVALID"})
        try:
            claims = verifier(credential, client_id)
        except Exception:
            raise HTTPException(status_code=401, detail={"code": "GOOGLE_CREDENTIAL_INVALID"}) from None
        token_nonce = claims.get("nonce")
        if not isinstance(token_nonce, str) or not hmac.compare_digest(token_nonce, nonce):
            raise HTTPException(status_code=403, detail={"code": "GOOGLE_NONCE_INVALID"})
        email = str(claims.get("email") or "").strip().casefold()
        if claims.get("iss") not in {"accounts.google.com", "https://accounts.google.com"}:
            raise HTTPException(status_code=403, detail={"code": "GOOGLE_ISSUER_INVALID"})
        if claims.get("aud") != client_id:
            raise HTTPException(status_code=403, detail={"code": "GOOGLE_AUDIENCE_INVALID"})
        if claims.get("email_verified") is not True or str(claims.get("hd") or "").casefold() != domain:
            raise HTTPException(status_code=403, detail={"code": "GOOGLE_DOMAIN_REQUIRED"})
        if not _email_is_allowed(email, domain) or not claims.get("sub"):
            raise HTTPException(status_code=403, detail={"code": "GOOGLE_DOMAIN_REQUIRED"})
        return str(claims["sub"]), email

    def set_session_cookie(response: Response, raw: str, expires: int) -> None:
        response.set_cookie(
            SESSION_COOKIE, raw, max_age=max(0, expires - int(time.time())),
            httponly=True, secure=secure_cookie, samesite="lax", path="/",
        )
        response.delete_cookie(PENDING_COOKIE, path="/")

    def employee_for_session(request: Request) -> tuple[dict[str, Any], Any]:
        raw = request.cookies.get(SESSION_COOKIE, "")
        session = store.get_session(raw) if raw else None
        employee = None
        if session:
            profile = getattr(directory, "profile", None)
            employee = profile(session["employee_id"]) if profile else directory.lookup(session["employee_id"])
        if not session or not employee:
            if raw:
                store.revoke_session(raw)
            raise HTTPException(status_code=401, detail={"code": "GOOGLE_SESSION_REQUIRED"})
        return session, employee

    @router.get("/config")
    async def google_config(response: Response) -> dict[str, Any]:
        if not client_id:
            return {"enabled": False, "client_id": ""}
        csrf_value, nonce = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        response.set_cookie(GOOGLE_CSRF_COOKIE, csrf_value, max_age=600, httponly=False, secure=secure_cookie, samesite="lax", path="/")
        response.set_cookie(GOOGLE_NONCE_COOKIE, nonce, max_age=600, httponly=False, secure=secure_cookie, samesite="lax", path="/")
        return {"enabled": True, "client_id": client_id, "nonce": nonce}

    @router.post("")
    async def google_credential(payload: GoogleCredentialIn, request: Request, response: Response) -> dict[str, Any]:
        enabled()
        await rate_limit(request)
        if not payload.credential or not payload.nonce or not payload.g_csrf_token:
            raise HTTPException(status_code=401, detail={"code": "GOOGLE_CREDENTIAL_INVALID"})
        csrf(request, payload.g_csrf_token)
        sub, email = claims_for(payload.credential, payload.nonce, request)
        identity = store.identity_by_sub(sub)
        if identity:
            if identity["email"].casefold() != email:
                raise HTTPException(status_code=403, detail={"code": "GOOGLE_IDENTITY_CONFLICT"})
            employee_id = identity["employee_id"]
        else:
            by_email = directory.lookup_by_email(email)
            if by_email:
                employee_id = by_email["id"]
                email_owner = store.identity_by_email(email)
                if email_owner and email_owner["google_sub"] != sub:
                    raise HTTPException(status_code=409, detail={"code": "GOOGLE_ACCOUNT_ALREADY_LINKED"})
                if not email_owner and not store.bind_identity(sub, email, employee_id):
                    raise HTTPException(status_code=409, detail={"code": "GOOGLE_ACCOUNT_ALREADY_LINKED"})
            else:
                pending = secrets.token_urlsafe(32)
                csrf_value = request.cookies[GOOGLE_CSRF_COOKIE]
                store.create_pending(pending, sub, email, csrf_value)
                response.set_cookie(PENDING_COOKIE, pending, max_age=600, httponly=True, secure=secure_cookie, samesite="lax", path="/")
                response.delete_cookie(GOOGLE_NONCE_COOKIE, path="/")
                return {"status": "employee_id_required"}
        raw, expires = store.create_session(sub, email, employee_id)
        set_session_cookie(response, raw, expires)
        response.delete_cookie(GOOGLE_NONCE_COOKIE, path="/")
        return {"status": "authenticated", "employee": directory.profile(employee_id)}

    @router.post("/employee-id")
    async def google_employee_id(payload: EmployeeIdIn, request: Request, response: Response) -> dict[str, Any]:
        enabled()
        await rate_limit(request)
        csrf_value = csrf(request, request.headers.get("X-CSRF-Token", ""))
        pending_raw = request.cookies.get(PENDING_COOKIE, "")
        pending = store.get_pending(pending_raw, csrf_value) if pending_raw else None
        if not pending:
            raise HTTPException(status_code=401, detail={"code": "GOOGLE_PENDING_REQUIRED"})
        employee_id = payload.employee_id
        if employee_id == "000000" or not directory.lookup(employee_id):
            raise HTTPException(status_code=403, detail={"code": "INVALID_EMPLOYEE_ID"})
        email_owner = store.identity_by_email(pending["email"])
        id_owner = store.identity_by_employee_id(employee_id)
        if email_owner and email_owner["google_sub"] != pending["google_sub"]:
            raise HTTPException(status_code=409, detail={"code": "GOOGLE_ACCOUNT_ALREADY_LINKED"})
        if id_owner and id_owner["google_sub"] != pending["google_sub"]:
            raise HTTPException(status_code=409, detail={"code": "GOOGLE_EMPLOYEE_ALREADY_LINKED"})
        if not id_owner and not store.bind_identity(pending["google_sub"], pending["email"], employee_id):
            raise HTTPException(status_code=409, detail={"code": "GOOGLE_ACCOUNT_ALREADY_LINKED"})
        raw, expires = store.create_session(pending["google_sub"], pending["email"], employee_id)
        store.consume_pending(pending_raw)
        set_session_cookie(response, raw, expires)
        return {"status": "authenticated", "employee": directory.profile(employee_id)}

    @router.get("/me")
    async def google_me(request: Request) -> dict[str, Any]:
        enabled()
        _, employee = employee_for_session(request)
        return {"employee": employee}

    @router.post("/logout", status_code=204)
    async def google_logout(request: Request, response: Response) -> Response:
        csrf(request, request.headers.get("X-CSRF-Token", ""))
        raw = request.cookies.get(SESSION_COOKIE, "")
        if raw:
            store.revoke_session(raw)
        for cookie in (SESSION_COOKIE, PENDING_COOKIE, GOOGLE_CSRF_COOKIE, GOOGLE_NONCE_COOKIE):
            response.delete_cookie(cookie, path="/")
        response.status_code = 204
        return response

    return router
