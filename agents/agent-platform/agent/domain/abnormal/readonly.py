"""Read-only Abnormal (MES MKAC) client.

Abnormal reads are POST by backend design, so the gate here is a path allowlist:
only the four read endpoints of ``client.py`` may be reached. Stated limit: the
path alone cannot tell ``act`` values apart and ``/core/dynamics`` is the route for
any action of that service; list, count and statistics all use it.
"""
from __future__ import annotations

import os

from agent_core.readonly_session import ReadOnlySession

from .client import AbnormalClient

ABNORMAL_READ_PATHS: frozenset[str] = frozenset({
    "/core/dynamics",
    "/abnormal/abnormalForm/getForm",
    "/mes/handleAbnormal/handleAbnormal/getProcess",
    "/mes/handleAbnormal/handleAbnormal/getMachine",
})


def abnormal_allow(method: str, path: str) -> bool:
    return method == "POST" and path in ABNORMAL_READ_PATHS


def readonly_abnormal_client(username: str | None = None, password: str | None = None,
                             api_url: str | None = None) -> AbnormalClient:
    c = AbnormalClient(username, password, api_url)
    c.s = ReadOnlySession(
        allow=abnormal_allow,
        signin_url=f"{c.api_url}/user/signin",
        client_tag="svc-read",
        max_signins=int(os.getenv("SERVICE_SIGNIN_CAP", "3")),
        window_s=float(os.getenv("SERVICE_SIGNIN_WINDOW_S", "600")),
    )
    return c
