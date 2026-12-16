"""Registry tool: mỗi tool là hàm ``fn(tb, **args)`` đăng ký bằng ``@tool``."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal


@dataclass
class ToolSpec:
    name: str
    description: str
    params: dict
    required: list[str]
    kind: Literal["read", "write"]
    fn: Callable


REGISTRY: dict[str, ToolSpec] = {}


def tool(name, description, params=None, required=None):
    def deco(fn):
        REGISTRY[name] = ToolSpec(
            name=name,
            description=description,
            params=params or {},
            required=list(required or []),
            kind="write" if name.startswith("propose_") else "read",
            fn=fn,
        )
        return fn
    return deco


ORDER: tuple[str, ...] = (
    "get_overview",
    "search_machines",
    "get_machine_detail",
    "get_calibration_plan",
    "get_msa_plan",
    "get_daily_digest",
    "find_person",
    "get_alert_recipients",
    "read_uploaded_certificate",
    "propose_calibration_from_certificate",
    "check_permission",
    "search_docs",
    "navigate_page",
    "switch_language",           # 017 — tools/ui.py
    "browser_history",           # 017 — tools/ui.py
    "table_action",              # 018 — tools/ui.py
    "menu_action",               # 018 — tools/ui.py
    "point_element",             # 019 — tools/ui.py
    "notifications_panel",       # 019 — tools/ui.py
    "menu_search",               # 019 — tools/ui.py
    "logout_site",               # 020 — tools/ui.py
    "mark_notifications_read",   # 020 — tools/ui.py
    # --- 002 (chỗ giữ sẵn; tool chưa đăng ký thì schemas() tự bỏ qua) ---
    "list_departments",          # luồng A — tools/lookup.py
    "get_stuck_items",           # luồng B — tools/insight_tools.py
    "compare_groups",            # luồng B — tools/insight_tools.py
    "get_department_profile",    # B6 — tools/insight_tools.py
    "get_executive_report",      # tools/insight_tools.py
    "get_urgent_actions",        # tools/insight_tools.py
    "get_workload_forecast",     # tools/insight_tools.py
    "suggest_machine_id",        # luồng D — tools/write.py (tool ĐỌC)
    "prepare_form",              # luồng D — tools/write.py (tool ĐỌC)
    "propose_record_calibration",
    "propose_judge",
    "propose_create_machine",
    "propose_change_status",
    "propose_activate",
    "propose_msa_period",
    "propose_archive",
    "propose_update_machine",
)


def _fn(spec: ToolSpec) -> dict:
    return {"type": "function", "function": {"name": spec.name, "description": spec.description,
            "parameters": {"type": "object", "properties": spec.params or {}, "required": spec.required or []}}}


def schemas(kinds=("read", "write")) -> list[dict]:
    missing = set(REGISTRY) - set(ORDER)
    assert not missing, f"Tool chưa có trong ORDER: {sorted(missing)}"
    return [_fn(REGISTRY[name]) for name in ORDER
            if name in REGISTRY and REGISTRY[name].kind in kinds]
