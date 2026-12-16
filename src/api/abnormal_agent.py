"""Proxy from meibook to this repo's agent API v1 for the Abnormal chat mode.

The browser never sees the Abnormal service credential: this module logs in once,
caches the JWT, and re-logs in when the agent answers 401.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Mapping

import httpx

from src.api.principal import scoped_session_key
from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

LOGIN_PATH = "/agent/login"


class AbnormalAgentUnavailable(RuntimeError):
    """The Abnormal agent is not configured or refused the service login."""


@dataclass(frozen=True)
class AbnormalAgentConfig:
    base_url: str
    username: str
    password: str = field(repr=False)
    timeout_s: float


def load_config(env: Mapping[str, str] | None = None) -> AbnormalAgentConfig:
    """Read the agent connection settings; fail closed when any is missing."""
    source = os.environ if env is None else env
    missing = [
        name
        for name in ("ABNORMAL_AGENT_BASE", "ABNORMAL_AGENT_USER", "ABNORMAL_AGENT_PASS")
        if not source.get(name)
    ]
    if missing:
        raise AbnormalAgentUnavailable(
            "Abnormal agent is not configured: missing " + ", ".join(missing)
        )
    try:
        timeout_s = float(source.get("ABNORMAL_AGENT_TIMEOUT_S") or 90)
    except ValueError:
        timeout_s = 90.0
    return AbnormalAgentConfig(
        base_url=source["ABNORMAL_AGENT_BASE"].rstrip("/"),
        username=source["ABNORMAL_AGENT_USER"],
        password=source["ABNORMAL_AGENT_PASS"],
        timeout_s=timeout_s,
    )


class AbnormalTokenCache:
    """One service JWT shared by every request of this process."""

    def __init__(
        self,
        config: AbnormalAgentConfig,
        client: httpx.AsyncClient,
        login_path: str = LOGIN_PATH,
    ) -> None:
        self._config = config
        self._client = client
        self._login_path = login_path
        self._token = ""
        self._lock = asyncio.Lock()

    @property
    def config(self) -> AbnormalAgentConfig:
        return self._config

    def invalidate(self) -> None:
        self._token = ""

    async def token(self) -> str:
        if self._token:
            return self._token
        async with self._lock:
            if self._token:
                return self._token
            token = await self._login()
            self._token = token
            return token

    async def _login(self) -> str:
        try:
            response = await self._client.post(
                self._config.base_url + self._login_path,
                json={
                    "username": self._config.username,
                    "password": self._config.password,
                },
                timeout=self._config.timeout_s,
            )
        except httpx.HTTPError as exc:
            raise AbnormalAgentUnavailable("Abnormal agent login failed") from exc
        if response.status_code != 200:
            raise AbnormalAgentUnavailable(
                f"Abnormal agent login failed: HTTP {response.status_code}"
            )
        try:
            body = response.json()
        except ValueError as exc:
            raise AbnormalAgentUnavailable("Abnormal agent login returned invalid JSON") from exc
        token = (body or {}).get("token") or ""
        if not token:
            raise AbnormalAgentUnavailable("Abnormal agent login returned no token")
        return token


_verify_employee: Callable[[str], object] | None = None


def set_employee_verifier(verify: Callable[[str], object]) -> None:
    """Wire meibook's employee check; ``src.api.main`` calls this at import time."""
    global _verify_employee
    _verify_employee = verify


def _require_employee(employee_id: str) -> None:
    """Fail closed: never serve the Abnormal service identity to an unverified caller."""
    if _verify_employee is None:
        raise HTTPException(503, "EMPLOYEE_AUTH_NOT_WIRED")
    _verify_employee(employee_id)


def to_meibook_event(event: dict) -> dict | None:
    """Translate one agent SSE event into the vocabulary meibook renders."""
    kind = event.get("type")
    if kind == "answer":
        return {"type": "token", "content": event.get("text", "")}
    if kind == "token":
        return {"type": "token", "content": event.get("content", "")}
    if kind == "done":
        return {"type": "done", "result": event.get("result", {})}
    if kind == "error":
        return {
            "type": "error",
            "code": event.get("code", "INTERNAL"),
            "message": event.get("message", ""),
        }
    if kind == "plan":
        return {"type": "meta", "label": event.get("label") or "Lập kế hoạch tra cứu"}
    if kind == "tool_start":
        tool_name = event.get("tool") or ""
        label = event.get("label") or (
            f"Đang tra cứu: {tool_name}" if tool_name else "Đang xử lý dữ liệu"
        )
        return {"type": "meta", "label": label}
    if kind == "tool_end":
        return {"type": "meta", "label": event.get("label") or "Đã hoàn thành tra cứu"}
    if event.get("label"):
        return {"type": "meta", "label": event["label"]}
    return None


class AbnormalSessions:
    """One agent thread per meibook session, oldest binding evicted first."""

    def __init__(self, max_sessions: int = 500) -> None:
        self._threads: dict[str, str] = {}
        self._max_sessions = max_sessions

    def thread(self, session_id: str) -> str | None:
        return self._threads.get(scoped_session_key(session_id))

    def bind(self, session_id: str, thread_id: str) -> None:
        self._threads[scoped_session_key(session_id)] = thread_id
        while len(self._threads) > self._max_sessions:
            del self._threads[next(iter(self._threads))]


SESSIONS = AbnormalSessions()
_config: AbnormalAgentConfig | None = None
_http: httpx.AsyncClient | None = None
_cache: AbnormalTokenCache | None = None
_sessions_lock = asyncio.Lock()


def _state() -> tuple[AbnormalAgentConfig, httpx.AsyncClient, AbnormalTokenCache]:
    """Resolve config and clients at request time, creating them on first use."""
    global _config, _http, _cache
    if _config is None:
        _config = load_config()
    if _http is None:
        _http = httpx.AsyncClient(timeout=_config.timeout_s)
    if _cache is None or _cache.config is not _config:
        _cache = AbnormalTokenCache(_config, _http)
    return _config, _http, _cache


class AbnormalQueryIn(BaseModel):
    session_id: str
    question: str
    employee_id: str


class AbnormalStopIn(BaseModel):
    session_id: str
    employee_id: str


async def _send(
    cfg: AbnormalAgentConfig,
    client: httpx.AsyncClient,
    cache: AbnormalTokenCache,
    path: str,
    payload: dict,
) -> httpx.Response:
    return await client.post(
        cfg.base_url + path,
        json=payload,
        headers={"Authorization": f"Bearer {await cache.token()}"},
        timeout=cfg.timeout_s,
    )


async def _post(
    cfg: AbnormalAgentConfig,
    client: httpx.AsyncClient,
    cache: AbnormalTokenCache,
    path: str,
    payload: dict,
) -> httpx.Response:
    """POST once; on 401 re-login and retry exactly once."""
    response = await _send(cfg, client, cache, path, payload)
    if response.status_code == 401:
        cache.invalidate()
        response = await _send(cfg, client, cache, path, payload)
    return response


async def _open_stream(
    cfg: AbnormalAgentConfig,
    client: httpx.AsyncClient,
    cache: AbnormalTokenCache,
    path: str,
    payload: dict,
) -> httpx.Response:
    """Open the SSE body; on 401 re-login and retry exactly once."""
    response = None
    for _ in range(2):
        request = client.build_request(
            "POST",
            cfg.base_url + path,
            json=payload,
            headers={"Authorization": f"Bearer {await cache.token()}"},
        )
        response = await client.send(request, stream=True)
        if response.status_code != 401:
            return response
        await response.aclose()
        cache.invalidate()
    return response


async def _thread_for(
    cfg: AbnormalAgentConfig,
    client: httpx.AsyncClient,
    cache: AbnormalTokenCache,
    session_id: str,
) -> str:
    thread_id = SESSIONS.thread(session_id)
    if thread_id:
        return thread_id
    async with _sessions_lock:
        thread_id = SESSIONS.thread(session_id)
        if thread_id:
            return thread_id
        response = await _post(cfg, client, cache, "/agent/v1/threads", {"title": "Abnormal"})
        if response.status_code != 200:
            raise AbnormalAgentUnavailable(
                f"Abnormal agent refused to create a thread: HTTP {response.status_code}"
            )
        try:
            thread_id = (response.json() or {}).get("thread_id") or ""
        except ValueError as exc:
            raise AbnormalAgentUnavailable("Abnormal agent returned invalid thread JSON") from exc
        if not thread_id:
            raise AbnormalAgentUnavailable("Abnormal agent returned no thread id")
        SESSIONS.bind(session_id, thread_id)
        return thread_id


def _sse(event: dict) -> str:
    return "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"


def _error_event(code: str, message: str) -> str:
    return _sse({"type": "error", "code": code, "message": message})


async def _stream(
    cfg: AbnormalAgentConfig,
    client: httpx.AsyncClient,
    cache: AbnormalTokenCache,
    body: AbnormalQueryIn,
) -> AsyncIterator[str]:
    try:
        thread_id = await _thread_for(cfg, client, cache, body.session_id)
        response = await _open_stream(
            cfg,
            client,
            cache,
            f"/agent/v1/threads/{thread_id}/messages/stream",
            {"message": body.question},
        )
    except AbnormalAgentUnavailable:
        yield _error_event("INTERNAL", "Không kết nối được agent Abnormal.")
        return
    except httpx.HTTPError:
        yield _error_event("INTERNAL", "Không kết nối được agent Abnormal.")
        return
    try:
        if response.status_code == 401:
            yield _error_event("ABNORMAL_AUTH", "Phiên đăng nhập Abnormal đã hết hạn.")
            return
        if response.status_code != 200:
            code = "LLM_BUSY" if response.status_code in (409, 503) else "INTERNAL"
            yield _error_event(code, f"Agent Abnormal trả lỗi HTTP {response.status_code}.")
            return
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            raw = line[len("data:"):].strip()
            if not raw:
                continue
            try:
                event = json.loads(raw)
            except ValueError:
                continue
            mapped = to_meibook_event(event)
            if mapped is not None:
                yield _sse(mapped)
    except httpx.HTTPError:
        yield _error_event("INTERNAL", "Agent Abnormal ngắt kết nối giữa chừng.")
    finally:
        await response.aclose()


router = APIRouter(prefix="/abnormal", tags=["abnormal"])


@router.post("/query/stream")
async def query_stream(body: AbnormalQueryIn) -> StreamingResponse:
    _require_employee(body.employee_id)
    try:
        cfg, client, cache = _state()
    except AbnormalAgentUnavailable:
        raise HTTPException(503, "ABNORMAL_AGENT_NOT_CONFIGURED")
    return StreamingResponse(
        _stream(cfg, client, cache, body),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/query/stop")
async def stop_query(body: AbnormalStopIn) -> Response:
    _require_employee(body.employee_id)
    try:
        cfg, client, cache = _state()
    except AbnormalAgentUnavailable:
        raise HTTPException(503, "ABNORMAL_AGENT_NOT_CONFIGURED")
    thread_id = SESSIONS.thread(body.session_id)
    if not thread_id:
        return Response(status_code=204)
    try:
        await _post(cfg, client, cache, f"/agent/v1/threads/{thread_id}/stop", {})
    except Exception:
        pass
    return Response(status_code=204)
