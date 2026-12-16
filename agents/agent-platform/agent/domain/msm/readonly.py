"""Read-only MSM client: a real :class:`MsmClient` whose session refuses every call
outside the read allowlist. Nothing in ``client.py`` changes; the session is replaced
after construction, so write paths, upload and re-sign-in all go through one gate.
"""
from __future__ import annotations

import os
import re

from agent_core.readonly_session import ReadOnlySession, SigninCapExceeded

from . import config
from .client import MsmAuthError, MsmClient

MSM_READ_API_IDS: frozenset[str] = frozenset({
    "MSM_MACHINE_GET_001",
    "MSM_MACHINE_CALIB_JUDGE_GET_001",
    "MSM_MACHINE_CALIB_JUDGE_GET_002",
    "MSA_JUDGE_GET_001",
    "SLM_USER_GET_001",
})

_GET_PATH = re.compile(r"/api/dynamic/([A-Z0-9_]+)/get")


def msm_allow(method: str, path: str) -> bool:
    if method != "GET":
        return False
    match = _GET_PATH.fullmatch(path)
    return bool(match) and match.group(1) in MSM_READ_API_IDS


class _MsmReadOnlySession(ReadOnlySession):
    def send(self, request, **kw):
        try:
            return super().send(request, **kw)
        except SigninCapExceeded as e:
            raise MsmAuthError("sign-in cap reached") from e


def readonly_msm_client(username: str | None = None, password: str | None = None) -> MsmClient:
    c = MsmClient(username, password)
    c.s = _MsmReadOnlySession(
        allow=msm_allow,
        signin_url=f"{config.KONG_URL}/user/signin",
        client_tag="svc-read",
        max_signins=int(os.getenv("SERVICE_SIGNIN_CAP", "3")),
        window_s=float(os.getenv("SERVICE_SIGNIN_WINDOW_S", "600")),
    )
    return c
