"""Parameterized proxy from meibook to this repo's agent API v1 (MSM/5M1E/Abnormal).

One ``DomainProxy`` per domain keeps the credential flow identical: the browser
never sees the upstream credential, this module logs in once, caches the JWT,
and re-logs in when the agent answers 401. Routes beyond the read-only query
endpoints are registered only for the capabilities declared in the spec, so
write-ish actions (confirm/cancel/forms) can never leak to domains that lack
them — this is the Meibook-side block against Abnormal's fake confirm.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field

import httpx

from src.api.principal import scoped_session_key
from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

LOGIN_PATH = "/agent/login"


class ProxyUnavailable(RuntimeError):
    """A domain agent is not configured or refused the service login."""


@dataclass(frozen=True)
class ProxyConfig:
    base_url: str
    username: str
    password: str = field(repr=False)
    timeout_s: float


@dataclass(frozen=True)
class ProxySpec:
    """Static description of one upstream agent behind a ``/<prefix>`` namespace."""

    prefix: str              # route prefix, e.g. "msm"
    title: str               # thread title + display name in errors, e.g. "5M1E"
    auth_code: str           # SSE error code when the session expired
    not_configured_code: str  # HTTP detail when config is missing
    caps: frozenset[str]     # subset of {"actions", "forms", "lookup"}

    @property
    def unavailable_code(self) -> str:
        """HTTP detail for upstream failures on capability routes."""
        return self.not_configured_code.replace("NOT_CONFIGURED", "UNAVAILABLE")


def load_config(spec: ProxySpec, env: Mapping[str, str] | None = None) -> ProxyConfig:
    """Read the agent connection settings; fail closed when any is missing."""
    source = os.environ if env is None else env
    prefix = spec.prefix.upper()
    missing = [
        name
        for name in (
            f"{prefix}_AGENT_BASE",
            f"{prefix}_AGENT_USER",
            f"{prefix}_AGENT_PASS",
        )
        if not source.get(name)
    ]
    if missing:
        raise ProxyUnavailable(
            f"{spec.title} agent is not configured: missing " + ", ".join(missing)
        )
    try:
        timeout_s = float(source.get(f"{prefix}_AGENT_TIMEOUT_S") or 90)
    except ValueError:
        timeout_s = 90.0
    return ProxyConfig(
        base_url=source[f"{prefix}_AGENT_BASE"].rstrip("/"),
        username=source[f"{prefix}_AGENT_USER"],
        password=source[f"{prefix}_AGENT_PASS"],
        timeout_s=timeout_s,
    )


class TokenCache:
    """One service JWT shared by every request of this process."""

    def __init__(
        self,
        config: ProxyConfig,
        client: httpx.AsyncClient,
        title: str,
        login_path: str = LOGIN_PATH,
    ) -> None:
        self._config = config
        self._client = client
        self._title = title
        self._login_path = login_path
        self._token = ""
        self._lock = asyncio.Lock()

    @property
    def config(self) -> ProxyConfig:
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
            raise ProxyUnavailable(f"{self._title} agent login failed") from exc
        if response.status_code != 200:
            raise ProxyUnavailable(
                f"{self._title} agent login failed: HTTP {response.status_code}"
            )
        try:
            body = response.json()
        except ValueError as exc:
            raise ProxyUnavailable(f"{self._title} agent login returned invalid JSON") from exc
        token = (body or {}).get("token") or ""
        if not token:
            raise ProxyUnavailable(f"{self._title} agent login returned no token")
        return token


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


class Sessions:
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


async def _send(
    cfg: ProxyConfig,
    client: httpx.AsyncClient,
    cache: TokenCache,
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
    cfg: ProxyConfig,
    client: httpx.AsyncClient,
    cache: TokenCache,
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
    cfg: ProxyConfig,
    client: httpx.AsyncClient,
    cache: TokenCache,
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


def _sse(event: dict) -> str:
    return "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"


def _error_event(code: str, message: str) -> str:
    return _sse({"type": "error", "code": code, "message": message})


class QueryIn(BaseModel):
    session_id: str
    question: str
    employee_id: str


class ActionIn(BaseModel):
    session_id: str
    employee_id: str


class FormIn(BaseModel):
    session_id: str
    employee_id: str
    kind: str
    values: dict = {}
    action_id: str | None = None


class DomainProxy:
    """One upstream agent API v1 behind a ``/<prefix>`` route namespace."""

    def __init__(self, spec: ProxySpec) -> None:
        self.spec = spec
        self.sessions = Sessions()
        self.router = self._build_router()
        self._config: ProxyConfig | None = None
        self._http: httpx.AsyncClient | None = None
        self._cache: TokenCache | None = None
        self._sessions_lock = asyncio.Lock()
        self._verify_employee: Callable[[str], object] | None = None

    def set_employee_verifier(self, verify: Callable[[str], object]) -> None:
        """Wire meibook's employee check; ``src.api.main`` calls this at import time."""
        self._verify_employee = verify

    def _require_employee(self, employee_id: str) -> None:
        """Fail closed: never serve the upstream identity to an unverified caller."""
        if self._verify_employee is None:
            raise HTTPException(503, "EMPLOYEE_AUTH_NOT_WIRED")
        self._verify_employee(employee_id)

    def _state(self) -> tuple[ProxyConfig, httpx.AsyncClient, TokenCache]:
        """Resolve config and clients at request time, creating them on first use."""
        if self._config is None:
            self._config = load_config(self.spec)
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=self._config.timeout_s)
        if self._cache is None or self._cache.config is not self._config:
            self._cache = TokenCache(self._config, self._http, self.spec.title)
        return self._config, self._http, self._cache

    async def _thread_for(
        self,
        cfg: ProxyConfig,
        client: httpx.AsyncClient,
        cache: TokenCache,
        session_id: str,
    ) -> str:
        thread_id = self.sessions.thread(session_id)
        if thread_id:
            return thread_id
        async with self._sessions_lock:
            thread_id = self.sessions.thread(session_id)
            if thread_id:
                return thread_id
            response = await _post(
                cfg, client, cache, "/agent/v1/threads", {"title": self.spec.title}
            )
            if response.status_code != 200:
                raise ProxyUnavailable(
                    f"{self.spec.title} agent refused to create a thread: "
                    f"HTTP {response.status_code}"
                )
            try:
                thread_id = (response.json() or {}).get("thread_id") or ""
            except ValueError as exc:
                raise ProxyUnavailable(
                    f"{self.spec.title} agent returned invalid thread JSON"
                ) from exc
            if not thread_id:
                raise ProxyUnavailable(f"{self.spec.title} agent returned no thread id")
            self.sessions.bind(session_id, thread_id)
            return thread_id

    async def _stream(
        self,
        cfg: ProxyConfig,
        client: httpx.AsyncClient,
        cache: TokenCache,
        body: QueryIn,
    ) -> AsyncIterator[str]:
        try:
            thread_id = await self._thread_for(cfg, client, cache, body.session_id)
            response = await _open_stream(
                cfg,
                client,
                cache,
                f"/agent/v1/threads/{thread_id}/messages/stream",
                {"message": body.question},
            )
        except ProxyUnavailable:
            yield _error_event("INTERNAL", f"Không kết nối được agent {self.spec.title}.")
            return
        except httpx.HTTPError:
            yield _error_event("INTERNAL", f"Không kết nối được agent {self.spec.title}.")
            return
        try:
            if response.status_code == 401:
                yield _error_event(
                    self.spec.auth_code,
                    f"Phiên đăng nhập {self.spec.title} đã hết hạn.",
                )
                return
            if response.status_code != 200:
                code = "LLM_BUSY" if response.status_code in (409, 503) else "INTERNAL"
                yield _error_event(
                    code, f"Agent {self.spec.title} trả lỗi HTTP {response.status_code}."
                )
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
            yield _error_event(
                "INTERNAL", f"Agent {self.spec.title} ngắt kết nối giữa chừng."
            )
        finally:
            await response.aclose()

    async def _forward_action(self, action_id: str, verb: str, body: ActionIn) -> Response:
        self._require_employee(body.employee_id)
        try:
            cfg, client, cache = self._state()
        except ProxyUnavailable:
            raise HTTPException(503, self.spec.not_configured_code)
        thread_id = self.sessions.thread(body.session_id)
        if not thread_id:
            raise HTTPException(404, "SESSION_NOT_FOUND")
        try:
            response = await _post(
                cfg,
                client,
                cache,
                f"/agent/v1/actions/{action_id}/{verb}",
                {"thread_id": thread_id},
            )
        except ProxyUnavailable:
            raise HTTPException(503, self.spec.unavailable_code)
        except httpx.HTTPError:
            raise HTTPException(502, self.spec.unavailable_code)
        if response.status_code == 401:
            raise HTTPException(503, self.spec.unavailable_code)
        return Response(
            content=response.content,
            status_code=response.status_code,
            media_type="application/json",
        )

    def _build_router(self) -> APIRouter:
        spec = self.spec
        router = APIRouter(prefix=f"/{spec.prefix}", tags=[spec.prefix])

        @router.post("/query/stream")
        async def query_stream(body: QueryIn) -> StreamingResponse:
            self._require_employee(body.employee_id)
            try:
                cfg, client, cache = self._state()
            except ProxyUnavailable:
                raise HTTPException(503, spec.not_configured_code)
            return StreamingResponse(
                self._stream(cfg, client, cache, body),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        @router.post("/query/stop")
        async def stop_query(body: ActionIn) -> Response:
            self._require_employee(body.employee_id)
            try:
                cfg, client, cache = self._state()
            except ProxyUnavailable:
                raise HTTPException(503, spec.not_configured_code)
            thread_id = self.sessions.thread(body.session_id)
            if not thread_id:
                return Response(status_code=204)
            try:
                await _post(cfg, client, cache, f"/agent/v1/threads/{thread_id}/stop", {})
            except Exception:
                pass
            return Response(status_code=204)

        if "actions" in spec.caps:

            @router.post("/actions/{action_id}/confirm")
            async def confirm_action(action_id: str, body: ActionIn) -> Response:
                return await self._forward_action(action_id, "confirm", body)

            @router.post("/actions/{action_id}/cancel")
            async def cancel_action(action_id: str, body: ActionIn) -> Response:
                return await self._forward_action(action_id, "cancel", body)

        if "forms" in spec.caps:

            @router.post("/forms/submit")
            async def submit_form(body: FormIn) -> Response:
                self._require_employee(body.employee_id)
                try:
                    cfg, client, cache = self._state()
                except ProxyUnavailable:
                    raise HTTPException(503, spec.not_configured_code)
                thread_id = await self._thread_for(cfg, client, cache, body.session_id)
                try:
                    response = await _post(
                        cfg,
                        client,
                        cache,
                        f"/agent/v1/threads/{thread_id}/forms",
                        {"kind": body.kind, "values": body.values, "action_id": body.action_id},
                    )
                except ProxyUnavailable:
                    raise HTTPException(503, spec.unavailable_code)
                except httpx.HTTPError:
                    raise HTTPException(502, spec.unavailable_code)
                if response.status_code == 401:
                    raise HTTPException(503, spec.unavailable_code)
                return Response(
                    content=response.content,
                    status_code=response.status_code,
                    media_type="application/json",
                )

        if "lookup" in spec.caps:

            @router.get("/lookup")
            async def lookup_category(kind: str, q: str = "", employee_id: str = "") -> Response:
                if employee_id:
                    self._require_employee(employee_id)
                try:
                    cfg, client, cache = self._state()
                except ProxyUnavailable:
                    raise HTTPException(503, spec.not_configured_code)
                try:
                    token = await cache.token()
                    response = await client.get(
                        f"{cfg.base_url}/agent/v1/lookup",
                        params={"kind": kind, "q": q},
                        headers={"Authorization": f"Bearer {token}"},
                        timeout=cfg.timeout_s,
                    )
                    if response.status_code == 401:
                        cache.invalidate()
                        token = await cache.token()
                        response = await client.get(
                            f"{cfg.base_url}/agent/v1/lookup",
                            params={"kind": kind, "q": q},
                            headers={"Authorization": f"Bearer {token}"},
                            timeout=cfg.timeout_s,
                        )
                except Exception:
                    raise HTTPException(502, spec.unavailable_code)
                return Response(
                    content=response.content,
                    status_code=response.status_code,
                    media_type="application/json",
                )

        return router


MSM = DomainProxy(ProxySpec(
    prefix="msm",
    title="MSM",
    auth_code="MSM_AUTH",
    not_configured_code="MSM_AGENT_NOT_CONFIGURED",
    caps=frozenset({"actions", "forms", "lookup"}),
))
FIVEM1E = DomainProxy(ProxySpec(
    prefix="fivem1e",
    title="5M1E",
    auth_code="FIVEM1E_AUTH",
    not_configured_code="FIVEM1E_AGENT_NOT_CONFIGURED",
    caps=frozenset(),
))
ABNORMAL = DomainProxy(ProxySpec(
    prefix="abnormal",
    title="Abnormal",
    auth_code="ABNORMAL_AUTH",
    not_configured_code="ABNORMAL_AGENT_NOT_CONFIGURED",
    caps=frozenset(),
))


def set_employee_verifier(verify: Callable[[str], object]) -> None:
    """Wire meibook's employee check on every domain proxy at once."""
    for proxy in (MSM, FIVEM1E, ABNORMAL):
        proxy.set_employee_verifier(verify)
