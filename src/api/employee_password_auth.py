"""Employee password authentication router.

Initial activation with an employee ID is weak and can be claimed by another
person. Callers must supply bounded per-IP and per-account rate limits.
"""
from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.auth.employee_password_reset import ResetDeliveryError, ResetPendingError

from src.auth.employee_password_store import EmployeePasswordStore
from src.auth.employee_session_store import EmployeeSessionStore

if TYPE_CHECKING:
    from src.auth.employee_password_reset import PasswordResetService


class IdentityInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    email: str | None = Field(default=None, min_length=3, max_length=254)
    identifier: str | None = Field(default=None, min_length=3, max_length=254)

    @model_validator(mode="after")
    def one_identity(self):
        values = [value.strip().casefold() for value in (self.email, self.identifier) if value]
        if not values or len(set(values)) != 1:
            raise ValueError("one identity is required")
        self.identifier = values[0]
        return self

class LoginInput(IdentityInput):
    password: str = Field(min_length=1, max_length=256)


class ActivationInput(LoginInput):
    new_password: str = Field(min_length=12, max_length=256)


class ResetRequestInput(IdentityInput):
    pass


class ChangeInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    password: str = Field(min_length=1, max_length=256)
    new_password: str = Field(min_length=12, max_length=256)

class ResetConfirmInput(IdentityInput):
    code: str = Field(min_length=6, max_length=16)
    new_password: str = Field(min_length=12, max_length=256)


def _parse_allowed_origins(
    raw_origins: str,
    *,
    allow_insecure_localhost: bool,
    allow_insecure_http: bool = False,
) -> frozenset[str]:
    origins = [item.strip() for item in str(raw_origins or "").split(",") if item.strip()]
    if not origins:
        raise ValueError("allowed_origin must not be empty")
    for origin in origins:
        parsed = urlsplit(origin)
        local_http = (allow_insecure_localhost and parsed.scheme == "http"
                      and parsed.hostname == "localhost")
        local_http = local_http or (allow_insecure_http and parsed.scheme == "http")
        if ((parsed.scheme != "https" and not local_http) or not parsed.hostname
                or parsed.username or parsed.password or parsed.path
                or parsed.query or parsed.fragment):
            raise ValueError("Origin must be HTTPS or explicitly enabled localhost")
    return frozenset(origins)


def create_employee_password_router(
    store: EmployeePasswordStore,
    *,
    lookup_employee_id: Callable[[str], str | None],
    lookup_email: Callable[[str], str | None] | None = None,
    rate_limit: Callable[[Request, str, str], None],
    allowed_origin: str,
    blocked: Callable[[str], bool] | None = None,
    session_ttl: int = 3600,
    allow_insecure_localhost: bool = False,
    allow_insecure_http: bool = False,
    session_store: EmployeeSessionStore | None = None,
    profile: Callable[[str], dict | None] | None = None,
    reset_service: "PasswordResetService | None" = None,
    verified_reset_recipient: Callable[[str], bool] = lambda _: False,
) -> APIRouter:
    allowed_origins = _parse_allowed_origins(
        allowed_origin,
        allow_insecure_localhost=allow_insecure_localhost,
        allow_insecure_http=allow_insecure_http,
    )
    if session_ttl <= 0:
        raise ValueError("session_ttl must be positive")
    router = APIRouter(prefix="/auth/password", tags=["employee-password"])
    sessions = session_store or EmployeeSessionStore(store.db_path)
    def origin_is_https(request: Request) -> bool:
        # Origin is mandatory and allow-listed on every mutating call, so it is
        # reliable behind a plain TLS terminator that adds no forwarded headers.
        return request.headers.get("origin", "").startswith("https://")

    def insecure_http(request: Request) -> bool:
        return not origin_is_https(request)

    def cookie(request: Request) -> str:
        return ("__Host-employee_session" if origin_is_https(request)
                else "employee_session_dev")

    def read_token(request: Request) -> str:
        return (request.cookies.get("__Host-employee_session")
                or request.cookies.get("employee_session_dev") or "")

    def revalidate(employee_id: str) -> bool:
        email = store.email_for_employee(employee_id)
        return bool(email and lookup_employee_id(email) == employee_id and not (blocked and blocked(employee_id)))

    def origin_allowed(request: Request) -> bool:
        origin = request.headers.get("origin", "")
        if origin in allowed_origins:
            return True
        # Test mode: a plain-HTTP page is trusted only when it is served from
        # the very host the request is addressed to (same-origin check).
        host = request.headers.get("host", "")
        return bool(allow_insecure_http and host and origin == f"http://{host}")

    def check_origin(request: Request) -> None:
        if (
            not origin_allowed(request)
            or request.headers.get("x-requested-with") != "employee-password-auth"
        ):
            raise HTTPException(403, "Request rejected")

    def get_session(request: Request):
        token = read_token(request)
        session = sessions.get(token, revalidate=revalidate)
        if not session:
            raise HTTPException(401, "Authentication required")
        return session

    def resolve(value: str) -> tuple[str, str] | None:
        value = value.strip().casefold()
        if "@" not in value:
            employee_id = value if re.fullmatch(r"[0-9]{6}", value) and value != "000000" else ""
            email = lookup_email(employee_id) if employee_id and lookup_email else None
            return (email.strip().casefold(), employee_id) if email and lookup_employee_id(email) == employee_id else None
        employee_id = lookup_employee_id(value)
        return (value, employee_id) if employee_id and employee_id != "000000" else None

    def session_profile(email: str, employee_id: str) -> dict | None:
        person = profile(employee_id) if profile else None
        if person is None:
            return None
        return {**person, "initial_password": store.must_change(email)}

    def issue(request: Request, response: Response, email: str, employee_id: str) -> dict:
        if blocked and blocked(employee_id):
            raise HTTPException(403, detail={"code": "ACCOUNT_LOCKED"})
        try:
            employee = session_profile(email, employee_id)
            issued = sessions.create(employee_id, ttl_seconds=session_ttl)
        except (sqlite3.Error, HTTPException):
            if request.url.path.endswith(("/activate", "/reset/confirm")):
                raise HTTPException(503, detail={"code": "PASSWORD_SAVED"}) from None
            raise
        response.set_cookie(cookie(request), issued.token, max_age=session_ttl,
                            secure=not insecure_http(request), httponly=True, samesite="strict", path="/")
        response.headers["Cache-Control"] = "no-store"
        return {"email": email, "employee_id": employee_id, "csrf_token": issued.csrf_token,
                "employee": employee}

    @router.post("/activate")
    def activate(payload: ActivationInput, request: Request, response: Response) -> dict:
        check_origin(request)
        resolved = resolve(payload.identifier)
        email = resolved[0] if resolved else payload.identifier
        rate_limit(request, "activate", email)
        # Legacy activation is only for absent accounts, never a password-change bypass.
        if ("@" not in payload.identifier or not resolved
                or store.status(*resolved) != "missing"
                or not store.activate(*resolved, payload.password, payload.new_password)):
            rate_limit(request, "activate:failed", email)
            raise HTTPException(400, "Activation failed")
        return issue(request, response, *resolved)

    @router.post("/login")
    def login(payload: LoginInput, request: Request, response: Response) -> dict:
        check_origin(request)
        resolved = resolve(payload.identifier) if re.fullmatch(r"[^@\s]+@meiko\.vn", payload.identifier) else None
        subject = resolved[0] if resolved else payload.identifier
        rate_limit(request, "login", subject)
        def invalid() -> HTTPException:
            rate_limit(request, "login:failed", subject)
            return HTTPException(401, "Invalid credentials")
        if not resolved:
            raise invalid()
        state = store.status(*resolved)
        if state == "conflict":
            raise invalid()
        if state == "missing":
            if payload.password != resolved[1]:
                raise invalid()
            # Directory additions need a persistent account before issuing a session.
            if not store.provision(*resolved) and store.status(*resolved) != "must_change":
                raise invalid()
        if not store.verify(*resolved, payload.password):
            raise invalid()
        return issue(request, response, *resolved)

    @router.post("/change", status_code=204)
    def change(payload: ChangeInput, request: Request, response: Response) -> Response:
        check_origin(request)
        session = get_session(request)
        token = read_token(request)
        if not sessions.validate_csrf(token, request.headers.get("x-csrf-token", ""), revalidate=revalidate):
            raise HTTPException(403, "Request rejected")
        email = store.email_for_employee(session.employee_id)
        if not email:
            raise HTTPException(400, "Password change failed")
        rate_limit(request, "change", email)
        def finish(connection):
            if reset_service:
                reset_service.invalidate(connection, f"{email}:{session.employee_id}")
            return sessions.retain_current(connection, session.employee_id, token)

        if not store.change(email, session.employee_id, payload.password, payload.new_password,
                            on_change=finish):
            rate_limit(request, "change:failed", email)
            raise HTTPException(400, "Password change failed")
        return Response(status_code=204, headers={"Cache-Control": "no-store"})

    @router.get("/session")
    def session_info(request: Request, response: Response) -> dict:
        session = get_session(request)
        response.headers["Cache-Control"] = "no-store"
        email = store.email_for_employee(session.employee_id)
        if not email:
            raise HTTPException(401, "Authentication required")
        return {
            "email": email,
            "employee_id": session.employee_id,
            "employee": session_profile(email, session.employee_id),
        }

    @router.post("/session")
    def refresh_csrf(request: Request, response: Response) -> dict:
        check_origin(request)
        session = get_session(request)
        csrf = sessions.rotate_csrf(
            read_token(request), revalidate=revalidate
        )
        if not csrf:
            raise HTTPException(401, "Authentication required")
        response.headers["Cache-Control"] = "no-store"
        return {"employee_id": session.employee_id, "csrf_token": csrf}

    @router.post("/logout", status_code=204)
    def logout(request: Request) -> Response:
        check_origin(request)
        get_session(request)
        token = read_token(request)
        csrf = request.headers.get("x-csrf-token", "")
        if not sessions.validate_csrf(token, csrf, revalidate=revalidate):
            raise HTTPException(403, "Request rejected")
        sessions.revoke(token)
        response = Response(status_code=204, headers={"Cache-Control": "no-store"})
        response.delete_cookie(
            cookie(request),
            path="/",
            secure=not insecure_http(request),
            httponly=True,
            samesite="strict",
        )
        return response

    @router.get("/config")
    def auth_config(request: Request, response: Response) -> dict:
        response.headers["Cache-Control"] = "no-store"
        return {"enabled": True, "reset_enabled": reset_service is not None,
                "insecure_http_allowed": allow_insecure_http,
                "reset_ttl": int(reset_service.ttl_seconds) if reset_service else 0,
                "reset_cooldown": int(reset_service.cooldown_seconds) if reset_service else 0}

    if reset_service is not None:
        if reset_service.db_path != str(store.db_path):
            raise ValueError("Password reset must share the account database")

        def reset_error(code: str, status: int = 400):
            return HTTPException(status, detail={"code": code})

        @router.post("/reset/request")
        def reset_request(payload: ResetRequestInput, request: Request, response: Response) -> dict:
            check_origin(request)
            resolved = resolve(payload.identifier)
            if not origin_is_https(request) and not allow_insecure_http:
                raise HTTPException(403, "HTTPS required")
            rate_limit(request, "reset_request", resolved[0] if resolved else payload.identifier)
            recipient = resolved[0] if resolved and verified_reset_recipient(resolved[0]) else None
            identity = f"{resolved[0]}:{resolved[1]}" if resolved else payload.identifier
            try:
                retry_after, expires = reset_service.issue(identity, recipient)
            except ResetPendingError:
                raise reset_error("RESET_PENDING", 409) from None
            except ResetDeliveryError:
                raise reset_error("RESET_MAIL_FAILED", 503) from None
            response.headers["Cache-Control"] = "no-store"
            return {"ok": True, "retry_after": retry_after,
                    "expires_in": int(expires)}

        @router.post("/reset/confirm")
        def reset_confirm(payload: ResetConfirmInput, request: Request, response: Response) -> dict:
            check_origin(request)
            resolved = resolve(payload.identifier)
            if not origin_is_https(request) and not allow_insecure_http:
                raise HTTPException(403, "HTTPS required")
            rate_limit(request, "reset_confirm", resolved[0] if resolved else payload.identifier)
            if not resolved or not verified_reset_recipient(resolved[0]):
                raise reset_error("CODE_INVALID")
            def apply(connection):
                return store.reset_password(connection, *resolved, payload.new_password)
            result = reset_service.check(f"{resolved[0]}:{resolved[1]}", re.sub(r"\s+", "", payload.code), apply=apply)
            if result != "OK":
                raise reset_error({"INVALID": "CODE_INVALID", "EXPIRED": "CODE_EXPIRED",
                                   "EXHAUSTED": "CODE_EXHAUSTED", "USED": "CODE_USED"}.get(result, "RESET_FAILED"))
            return issue(request, response, *resolved)

    return router
