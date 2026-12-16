"""Phụ thuộc dùng chung giữa API cũ, Chainlit và API v1."""
from __future__ import annotations

import hashlib
import time
from typing import Optional
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from domain.abnormal.client import AbnormalClient, AbnormalApiError, AbnormalAuthError
from domain.abnormal.kb import KB
from domain.abnormal.bundle import bundle

BEARER = HTTPBearer(auto_error=False)

KB_SHARED = KB()
SVC = bundle.service_factory(kb=KB_SHARED)

CLIENTS: dict[str, tuple[float, AbnormalClient]] = {}
CLIENTS_BY_USER: dict[str, AbnormalClient] = {}
SESSION_TTL = 3600 * 8

MAX_UPLOAD = 20 * 1024 * 1024
ALLOWED_TYPES = {
    "application/pdf": ".pdf",
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
}
ALLOWED_EXT = (".pdf", ".png", ".jpg", ".jpeg", ".webp")
MIME_EMPTY = {"", "application/octet-stream"}

MSG_401_INVALID = "JWT không hợp lệ hoặc hết hạn"
HDR_401 = {"WWW-Authenticate": "Bearer"}


def valid_upload_type(name: Optional[str], mime: Optional[str]) -> bool:
    """Cần cả đuôi hợp lệ và MIME type phù hợp."""
    filename = (name or "").lower()
    m = (mime or "").split(";", 1)[0].strip().lower()
    return filename.endswith(ALLOWED_EXT) and (m in ALLOWED_TYPES or m in MIME_EMPTY)


def get_auth_token(cred: Optional[HTTPAuthorizationCredentials] = Depends(BEARER)) -> Optional[str]:
    """Trích xuất Bearer token từ Authorization header."""
    if not cred:
        return None
    c = cred.credentials.strip()
    return c if c.startswith("Bearer ") else f"Bearer {c}"


def client_for_token(authorization: Optional[str]) -> tuple[str, AbnormalClient]:
    """JWT người dùng -> (cache key, AbnormalClient)."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Thiếu JWT Abnormal (Authorization: Bearer ...)", headers=HDR_401)

    token = authorization[7:]
    key = hashlib.sha256(token.encode()).hexdigest()[:24]
    now = time.time()

    # Xoá phiên hết hạn
    for k in [k for k, (t, _) in CLIENTS.items() if now - t > SESSION_TTL]:
        CLIENTS.pop(k, None)

    if key not in CLIENTS:
        try:
            client = AbnormalClient.from_token(token)
            client.username = str(getattr(client, "username", "") or "").lower()
        except Exception:
            raise HTTPException(401, MSG_401_INVALID, headers=HDR_401)

        try:
            client.verify()
        except AbnormalAuthError:
            raise HTTPException(401, MSG_401_INVALID, headers=HDR_401)

        CLIENTS[key] = (now, client)

    _, client = CLIENTS[key]
    client.username = str(getattr(client, "username", "") or "").lower()
    CLIENTS[key] = (now, client)
    return key, client


def current_client(authorization: Optional[str] = Depends(get_auth_token)) -> tuple[str, AbnormalClient]:
    """Dependency xác thực dùng chung (ISSUE-010): hàm đồng bộ chạy trong threadpool,
    không chặn event loop; lỗi hệ thống MES map thẳng sang 502."""
    try:
        return client_for_token(authorization)
    except AbnormalApiError as e:
        raise HTTPException(502, "Lỗi kiểm tra đăng nhập qua MES") from e
