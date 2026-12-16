"""Shared dependencies for the 5M1E app, Chainlit page, and API v1."""
from __future__ import annotations

import hashlib
import time
from typing import Optional

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from domain.fivem1e.bundle import bundle
from domain.fivem1e.client import Fivem1eApiError, Fivem1eAuthError, Fivem1eClient

BEARER = HTTPBearer(auto_error=False)
HDR_401 = {"WWW-Authenticate": "Bearer"}
MSG_401_INVALID = "JWT 5M1E không hợp lệ hoặc hết hạn"

SVC = bundle.service_factory()
CLIENTS: dict[str, tuple[float, Fivem1eClient]] = {}
CLIENTS_BY_USER: dict[str, Fivem1eClient] = {}
SESSION_TTL = 3600 * 8


def get_auth_token(cred: HTTPAuthorizationCredentials | None = Depends(BEARER)) -> str | None:
    if not cred:
        return None
    c = cred.credentials.strip()
    return c if c.startswith("Bearer ") else f"Bearer {c}"


def client_for_user(uid: str) -> Optional[Fivem1eClient]:
    return CLIENTS_BY_USER.get(uid)


def client_for_token(authorization: str | None) -> tuple[str, Fivem1eClient]:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Thiếu JWT 5M1E (Authorization: Bearer ...)", headers=HDR_401)
    token = authorization[7:]
    key = hashlib.sha256(token.encode()).hexdigest()[:24]
    now = time.time()
    for k in [k for k, (t, _) in CLIENTS.items() if now - t > SESSION_TTL]:
        CLIENTS.pop(k, None)
    if key not in CLIENTS:
        try:
            client = Fivem1eClient.from_token(token)
            client.username = str(client.username or "").lower()
        except Exception:
            raise HTTPException(401, MSG_401_INVALID, headers=HDR_401)
        try:
            client.verify()
        except Fivem1eAuthError:
            raise HTTPException(401, MSG_401_INVALID, headers=HDR_401)
        CLIENTS[key] = (now, client)
    t, client = CLIENTS[key]
    client.username = str(client.username or "").lower()
    CLIENTS[key] = (now, client)
    return key, client


def current_client(authorization: str | None = Depends(get_auth_token)) -> tuple[str, Fivem1eClient]:
    try:
        return client_for_token(authorization)
    except Fivem1eApiError as e:
        raise HTTPException(502, f"Lỗi kiểm tra đăng nhập qua 5M1E: {e}") from e
