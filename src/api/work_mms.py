"""Read-only MMS tools exposed to the unified Work agent.

The vendored platform owns MMS tool schemas and their strict views/parameter
allowlists. Work invokes those functions directly; it does not start a second
MMS agent/LLM loop.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import sys
from datetime import date
from pathlib import Path
from typing import Any

from src.api.work_agent import Tool, ToolResult

_AGENT_ROOT = (
    Path(__file__).resolve().parents[2]
    / "agents" / "agent-platform" / "agent"
)
if str(_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(_AGENT_ROOT))

from domain.mms.client import MmsViewClient  # noqa: E402
from domain.mms.tools.registry import TOOLS as _MMS_TOOLS  # noqa: E402

# Import executes decorators that register the read-only tool implementations.
importlib.import_module("domain.mms.tools.read")  # noqa: E402


MAX_RESULT_CHARS = 12000
_MMS_READ_TOOL_NAMES = frozenset({
    "search_machines",
    "get_machine_current_state",
    "get_downtime",
    "get_output_and_oee",
    "get_availability",
    "get_monitor",
    "get_pm_tasks",
    "get_pm_overdue",
    "get_pm_completion",
    "get_work_orders",
    "get_material_usage",
})


def tool_catalog() -> tuple[Tool, ...]:
    """Build Work schemas from the vendored read-only MMS tool registry."""
    result = []
    for name, spec in _MMS_TOOLS.items():
        if name not in _MMS_READ_TOOL_NAMES:
            continue
        schema = dict(spec["parameters"])
        schema["additionalProperties"] = False
        result.append(Tool(
            name=f"mms_{name}",
            description=f"MMS (bảo trì, máy móc): {spec['description']}",
            arg=None,
            guest_allowed=True,
            argument_schema=schema,
        ))
    return tuple(result)


MMS_TOOLS = tool_catalog()
MMS_TOOL_BY_NAME = {item.name: item for item in MMS_TOOLS}


def configured(env: dict[str, str] | None = None) -> bool:
    source = os.environ if env is None else env
    return bool(
        (source.get("MMS_VIEW_API_URL") or "").strip()
        and (source.get("MMS_VIEW_API_KEY") or "").strip()
    )


def _client() -> MmsViewClient:
    return MmsViewClient(
        base_url=(os.getenv("MMS_VIEW_API_URL") or "").strip(),
        api_key=os.getenv("MMS_VIEW_API_KEY") or "",
    )


def _within_anchor(client, args: dict[str, Any]):
    """Never query MMS past its data mark; a later range would look like 'no events'."""
    if "to_date" not in args:
        return args, None
    try:
        end = date.fromisoformat(str(args["to_date"]))
        anchor = client.get_anchor().as_of_date
    except Exception:
        return args, None
    if end <= anchor:
        return args, None
    if "from_date" in args:
        try:
            if date.fromisoformat(str(args["from_date"])) > anchor:
                return args, "after_anchor"
        except ValueError:
            return args, None
    fixed = {**args, "to_date": anchor.isoformat()}
    return fixed, {"requested_to": str(args["to_date"]), "to_date": anchor.isoformat()}


def _run(name: str, args: dict[str, Any]) -> ToolResult:
    if not configured():
        return ToolResult("Nguồn dữ liệu MMS chưa được cấu hình.", status="UNAVAILABLE")
    spec = _MMS_TOOLS.get(name)
    if name not in _MMS_READ_TOOL_NAMES or spec is None:
        return ToolResult("Công cụ MMS không hợp lệ.", status="ERROR")
    client = _client()
    adjusted = None
    try:
        args, adjusted = _within_anchor(client, args)
        if adjusted == "after_anchor":
            return ToolResult(
                "Khoảng ngày yêu cầu nằm hoàn toàn sau mốc dữ liệu MMS; chưa có dữ liệu để trả lời. "
                "Không coi là không phát sinh.", status="PARTIAL",
                details={"range_adjusted": adjusted},
            )
        data = spec["fn"](client, **args)
    except Exception as exc:  # do not expose upstream response details
        return ToolResult(
            f"Không truy vấn được MMS ({type(exc).__name__}); "
            "không suy đoán dữ liệu.", status="UNAVAILABLE"
        )
    if not isinstance(data, dict):
        return ToolResult("MMS trả về kết quả không hợp lệ.", status="ERROR")
    anchor = data.get("data_as_of")
    unavailable = bool(data.get("unavailable"))
    title = (
        f"MMS · dữ liệu đến {anchor}"
        if anchor
        else "MMS · dữ liệu chưa xác định mốc"
    )
    payload = dict(data)
    if isinstance(adjusted, dict):
        payload["range_adjusted"] = adjusted
        payload["note_range"] = (
            f"Khoảng ngày được cắt từ {adjusted['requested_to']} xuống {adjusted['to_date']} "
            "vì MMS chỉ có dữ liệu đến mốc này; không coi các ngày sau đó là không phát sinh."
        )
    missing_state = (name == 'get_machine_current_state' and data.get('found') and not any(
        row.get('state_code') is not None or row.get('state_name')
        for row in data.get('rows') or [] if isinstance(row, dict)
    ))
    if missing_state:
        payload['warning'] = 'Có máy nhưng thiếu trạng thái, không suy thành Offline.'
    if unavailable:
        payload["warning"] = (
            "MMS Views API không khả dụng; không có số liệu để trả lời. "
            "Không suy đoán hoặc trình bày total=0 như dữ liệu xác nhận."
        )
    try:
        text = json.dumps(payload, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return ToolResult("MMS trả về kết quả không hợp lệ.", status="ERROR")
    partial = len(text) > MAX_RESULT_CHARS or (isinstance(data.get("total"), int) and isinstance(data.get("rows"), list) and data["total"] > len(data["rows"]))
    if len(text) > MAX_RESULT_CHARS:
        text = text[:MAX_RESULT_CHARS] + "… (đã rút gọn)"
    source = {
        "title": title,
        "type": "database",
        "source_scope": "mms",
        "preview": str(data.get("note") or data.get("total") or "")[0:200],
        "data_as_of": anchor,
        "unavailable": unavailable,
    }
    return ToolResult(
        text=text,
        sources=[source],
        material_ids=tuple(row['material_id'] for row in (data.get('rows') or [])
                           if isinstance(row, dict) and isinstance(row.get('material_id'), str))
        if name == 'get_material_usage' and not unavailable else (),
        status=("UNAVAILABLE" if unavailable else "NOT_FOUND" if data.get("found") is False
                else "PARTIAL" if partial or missing_state else "VERIFIED" if anchor else "UNVERIFIED"),
        details={
            "data_as_of": anchor,
            "unavailable": bool(data.get("unavailable")),
        },
    )


def build_backends() -> dict[str, Any]:
    """Return async backends so MMS HTTP calls do not block the event loop."""
    backends = {}
    for name in MMS_TOOL_BY_NAME:
        upstream_name = name.removeprefix("mms_")

        async def run(args, _ctx, _name=upstream_name):
            return await asyncio.to_thread(_run, _name, args)

        backends[name] = run
    return backends
