"""Đọc số liệu thống kê theo sản phẩm / thiết bị từ tab Statistics của MES."""
from __future__ import annotations

from typing import Any
from .. import rules
from ..client import AbnormalApiError, AbnormalClient
from .registry import tool

_ACTS = {
    "product": "AB_PRODUCT_00_GETSTAT_2",
    "machine": "AB_P_00_GETSTAT_07",
}
_TYPES = {"product": "Product_Id", "machine": "Machine_Id"}
_WINDOWS = {"all": None, "1y": 365, "1m": 30, "1w": 7}


def _bad(field: str, value: Any) -> dict[str, Any]:
    return {"error": "BAD_ARGS", "field": field, "value": repr(value),
            "message": f"Giá trị '{field}' không hợp lệ"}


def _time_text(window: str, now: Any) -> str:
    """Rolling window in integer unix seconds; 'all' sends an empty Time."""
    days = _WINDOWS[window]
    if days is None:
        return ""
    to_s = int(now.timestamp())
    from_s = to_s - days * 86400
    return f" where Found_Date <= {to_s} && Found_Date >= {from_s} "


def _post_statistics(client: AbnormalClient, scope: str, condition: dict[str, Any]) -> list[dict]:
    """Call the statistics action; the read-only gate allows /core/dynamics."""
    act = _ACTS[scope]
    abnormal = "AB_PRODUCT_MKHC" if scope == "product" else "AB_MACHINE_MKHC"
    url = f"{client.api_url}/core/dynamics?abnormal={abnormal}&act={act}"
    body = {"ServiceName": "abnormal", "ActionName": act, "Condition": condition}

    client._ensure()
    tok = client.token
    response = client.s.post(url, json=body, timeout=20)
    if response.status_code == 401 and not client.token_only:
        with client._lock:
            if client.token == tok:
                client.signin()
        response = client.s.post(url, json=body, timeout=20)
    if response.status_code != 200:
        raise AbnormalApiError(f"get_statistics HTTP {response.status_code}")
    payload = response.json()
    if payload.get("code") != 200:
        raise AbnormalApiError(f"get_statistics error: {payload.get('message')}")
    return payload.get("data") or []


@tool(
    name="get_statistics",
    description="Thống kê số báo cáo bất thường theo sản phẩm hoặc thiết bị, theo kỳ tất cả/1 năm/1 tháng/1 tuần (khớp tab Thống kê của website).",
    parameters={
        "type": "object",
        "properties": {
            "scope": {"type": "string", "description": "Phạm vi: product (theo mã hàng) hoặc machine (theo thiết bị)"},
            "window": {"type": "string", "description": "Kỳ thống kê: all|1y|1m|1w (tính từ hiện tại)"},
        },
        "required": ["scope", "window"],
    }
)
def get_statistics(client: AbnormalClient, scope: str, window: str) -> dict[str, Any]:
    if not isinstance(scope, str) or scope not in _ACTS:
        return _bad("scope", scope)
    if not isinstance(window, str) or window not in _WINDOWS:
        return _bad("window", window)

    condition = {"Type": _TYPES[scope], "Time": _time_text(window, rules.now())}
    rows = _post_statistics(client, scope, condition)
    total = 0
    for row in rows:
        try:
            total += int(row.get("Total") or 0)
        except (ValueError, TypeError):
            pass
    return {
        "scope": scope,
        "window": window,
        "rows": rows,
        "total": total,
        "source": _ACTS[scope],
    }
