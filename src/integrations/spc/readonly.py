"""Read-only gate for SPC: GET to a closed list of paths, nothing else.

No sign-in URL: the APIs used here answer without authentication.
"""
from __future__ import annotations

import sys
from pathlib import Path

from .client import SpcClient

_AGENT_ROOT = Path(__file__).resolve().parents[3] / "agents" / "agent-platform" / "agent"

SPC_READ_PATHS: frozenset[str] = frozenset({
    "/api/v1/spc/SPC_LinkChecksheet/GetAllLinkChecksheet",
    "/api/v1/spc/SPC_Main",
    "/api/v1/spc/SPC_Data",
    "/api/v1/spc/SPC_X_Chart",
    "/api/v1/spc/SPC_Data/GetListAPNByCategory",
    "/api/v1/spc/SPC_Data/GetListMachineByCategory",
    "/api/v1/spc/SPC_Data/GetListLotByCategory",
    "/api/v1/spc/SPC_Error/CheckMachineLockStatus",
})


def spc_allow(method: str, path: str) -> bool:
    return method == "GET" and path in SPC_READ_PATHS


def readonly_spc_client(api_url: str) -> SpcClient:
    if str(_AGENT_ROOT) not in sys.path:
        sys.path.insert(0, str(_AGENT_ROOT))
    from agent_core.readonly_session import ReadOnlySession

    session = ReadOnlySession(allow=spc_allow, signin_url="", client_tag="svc-read")
    return SpcClient(api_url, session=session)
