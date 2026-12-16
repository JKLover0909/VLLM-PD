"""Request principal bound to a server-side password session.

When enforcement is on, every employee ID supplied by a client must match the
principal resolved from the session cookie. Guest (000000) stays limited and
unauthenticated, as before.
"""
from __future__ import annotations

from contextvars import ContextVar
from typing import Optional

from fastapi import HTTPException

GUEST_ID = "000000"
_principal: ContextVar[Optional[str]] = ContextVar("employee_principal", default=None)


def set_principal(employee_id: Optional[str]):
    return _principal.set(employee_id)


def reset_principal(token) -> None:
    _principal.reset(token)


def current_principal() -> Optional[str]:
    return _principal.get()


def require_matching_principal(employee_id: Optional[str], enforced: bool) -> None:
    """Raise 401/403 unless the claimed ID belongs to the session principal."""
    if not enforced:
        return
    claimed = (employee_id or "").strip()
    if claimed == GUEST_ID:
        return
    principal = _principal.get()
    if principal is None:
        raise HTTPException(401, detail={
            "code": "AUTH_REQUIRED", "message": "Vui lòng đăng nhập."})
    if claimed != principal:
        raise HTTPException(403, detail={
            "code": "INVALID_EMPLOYEE_ID", "message": "Mã nhân viên không hợp lệ."})


GUEST_OWNER = "guest"


def session_owner() -> str:
    """Owner label for session binding: the session principal, else guest."""
    return _principal.get() or GUEST_OWNER


def scoped_session_key(session_id: str) -> str:
    """In-memory key that keeps different owners' session IDs apart."""
    return f"{session_owner()}\0{session_id}"
