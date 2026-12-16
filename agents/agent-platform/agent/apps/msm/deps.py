"""Phụ thuộc dùng chung giữa API cũ, Chainlit và API v1.

Tách khỏi `server.py` để `chainlit_app.py` (được `mount_chainlit` nạp như module
riêng) dùng đúng MỘT `AgentService`/cache client, không tạo instance thứ hai.
"""
from __future__ import annotations

import hashlib
import time

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from agent_core.retrieval.embedding import from_config as embedding_from_config
from domain.msm.client import MsmApiError, MsmAuthError, MsmClient
from domain.msm.kb import KB
from domain.msm.bundle import bundle

BEARER = HTTPBearer(auto_error=False)
# 401 chuẩn hoá: thông điệp cố định + header (ISSUE-010) — không lộ exception/body upstream
HDR_401 = {"WWW-Authenticate": "Bearer"}
MSG_401_INVALID = "JWT không hợp lệ hoặc hết hạn"


def get_auth_token(cred: HTTPAuthorizationCredentials | None = Depends(BEARER)) -> str | None:
    if not cred:
        return None
    c = cred.credentials.strip()
    return c if c.startswith("Bearer ") else f"Bearer {c}"

KB_SHARED = KB(embedding_provider=embedding_from_config())
SVC = bundle.service_factory(kb=KB_SHARED)
CLIENTS: dict[str, tuple[float, MsmClient]] = {}
CLIENTS_BY_USER: dict[str, MsmClient] = {}
SESSION_TTL = 3600 * 8
MAX_UPLOAD = 20 * 1024 * 1024
ALLOWED_TYPES = {"application/pdf": ".pdf", "image/png": ".png",
                 "image/jpeg": ".jpg", "image/webp": ".webp"}
ALLOWED_EXT = (".pdf", ".png", ".jpg", ".jpeg", ".webp")
MIME_EMPTY = {"", "application/octet-stream"}


def valid_upload_type(name: str | None, mime: str | None) -> bool:
    """Cần CẢ đuôi hợp lệ VÀ mime hợp lệ (hoặc rỗng/octet-stream) — không chỉ một trong hai."""
    filename = (name or "").lower()
    m = (mime or "").split(";", 1)[0].strip().lower()
    return filename.endswith(ALLOWED_EXT) and (m in ALLOWED_TYPES or m in MIME_EMPTY)


def client_for_token(authorization: str | None) -> tuple[str, MsmClient]:
    """JWT người dùng → (cache key, MsmClient). Kong kiểm chữ ký trước khi tạo phiên."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Thiếu JWT MSM (Authorization: Bearer ...)", headers=HDR_401)
    token = authorization[7:]
    key = hashlib.sha256(token.encode()).hexdigest()[:24]
    now = time.time()
    for k in [k for k, (t, _) in CLIENTS.items() if now - t > SESSION_TTL]:
        CLIENTS.pop(k, None)
    if key not in CLIENTS:
        try:
            client = MsmClient.from_token(token)
            client.username = str(client.username or "").lower()   # "Admin"/"admin" là một người
        except Exception:  # noqa: BLE001 — không ghép exception vào thông điệp (ISSUE-010)
            raise HTTPException(401, MSG_401_INVALID, headers=HDR_401)
        try:
            client.verify()                      # Kong kiểm chữ ký TRƯỚC khi tạo session (B1)
        except MsmAuthError:
            raise HTTPException(401, MSG_401_INVALID, headers=HDR_401)
        CLIENTS[key] = (now, client)
    t, client = CLIENTS[key]
    client.username = str(client.username or "").lower()
    CLIENTS[key] = (now, client)
    return key, client


def current_client(authorization: str | None = Depends(get_auth_token)) -> tuple[str, MsmClient]:
    """Dependency xác thực dùng chung (ISSUE-010): hàm đồng bộ → FastAPI chạy trong
    threadpool, endpoint `async def` không chặn event loop khi token chưa có trong cache;
    lỗi upstream (Kong) map thẳng 502 thay vì để nổ 500."""
    try:
        return client_for_token(authorization)   # gọi theo tên module-global: monkeypatch trong test còn hiệu lực
    except MsmApiError as e:
        raise HTTPException(502, "Lỗi kiểm tra đăng nhập qua MSM") from e
