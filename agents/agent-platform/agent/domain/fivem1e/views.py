"""Code-built table views for 5M1E list tools (design D3) and the per-turn view collector (D1 rev).

A view travels only in ``done.result.views`` (and ``ask()``'s result). It never reaches the model,
``tool_end``, the ``answer`` event, ``executed_tools`` or graph state: ``graph/nodes.py`` ``_execute``
pops it from the tool result and hands it to ``collect``; ``service.py`` opens a collector per turn with
``start_turn`` and reads it after the graph ends. Nothing here is checkpointed.
"""
from __future__ import annotations

import json
import re
from contextvars import ContextVar
from typing import Any

from . import compact, export
from .context import _SCOPE_STATUS

VIEW_ROW_LIMIT = compact.MAX_ROWS          # the model and the table show the same rows
REPORT_COLUMNS = ["Mã báo cáo", "Mã quản lý", "Nội dung thay đổi", "Bộ phận", "Loại thay đổi", "Hạng",
                  "Bước đang chờ"]
REPORT_KEYS = ("report_id", "manage_code", "changes", "department_name", "change_type_name", "rank",
               "current_step")
SEARCH_TITLE = "Kết quả tìm báo cáo"
LIST_TITLE = "Danh sách báo cáo"
STEP_TITLE = "Báo cáo {status} ở bước {step}"
TRUNCATED_NOTE = "Dữ liệu chỉ gồm 4800 báo cáo đầu tiên (giới hạn số trang); số liệu có thể thiếu."

_TURN: ContextVar[dict[str, Any] | None] = ContextVar("fivem1e_views", default=None)

def _cell(value: Any) -> str:
    return "" if value is None else str(value)

def step_title(step: str, status: str) -> str:
    return STEP_TITLE.format(status=_SCOPE_STATUS.get(status, "đang chờ"), step=step)

def report_table(title: str, rows: list[dict], total: int, truncated: bool, show: int) -> dict[str, Any]:
    """Table view of ``reports.summarize`` rows.

    ``rows`` = ALL matched reports (export); ``show`` = how many rows the model sees
    (``min(len(shown), VIEW_ROW_LIMIT)``), so the table shows exactly those rows.
    """
    cells = [[_cell(row.get(key)) for key in REPORT_KEYS] for row in rows]
    export_cells, export_note = export.export_rows(cells)
    return {
        "kind": "table",
        "title": title,
        "columns": list(REPORT_COLUMNS),
        "rows": cells[:max(0, min(show, VIEW_ROW_LIMIT))],
        "total": total,
        "truncated": bool(truncated),
        "note": TRUNCATED_NOTE if truncated else None,
        "export_rows": export_cells,
        "export_note": export_note,
    }

STATS_GROUP_LIMIT = 10
OVERVIEW_TITLE = "Tổng quan 5M1E"
NO_WAITING_STEP = "Không có bước chờ"

def overview_stats(total: int, groups: dict[str, dict], truncated: bool) -> dict[str, Any]:
    """Code-built 5M1E overview (design D5): KPIs + waiting charts, every number from ``count_reports``.

    ``groups`` keys: rank, drbfm, waiting_step, waiting_by_department; values are the full
    ``reports.count_reports`` dicts. The ``waiting`` KPI sums ALL waiting-step groups except the
    sentinel (not just the capped chart rows); charts show the first ``STATS_GROUP_LIMIT`` groups.
    """
    from .tools.lookup import WAITING_NOTE  # deferred: tools.lookup imports this module

    def _rows(source: dict) -> list[dict[str, Any]]:
        return [
            {"value": str(g["value"]), "count": int(g["count"])}
            for g in source.get("groups", [])[:STATS_GROUP_LIMIT]
        ]

    waiting_groups = [
        g for g in groups.get("waiting_step", {}).get("groups", [])
        if g["value"] != NO_WAITING_STEP
    ]
    kpis = [
        {"key": "total", "label": "Tổng báo cáo", "value": int(total)},
        {"key": "waiting", "label": "Đang chờ",
         "value": sum(int(g["count"]) for g in waiting_groups)},
        {"key": "rank_a", "label": "Hạng A",
         "value": sum(int(g["count"]) for g in groups.get("rank", {}).get("groups", [])
                      if str(g["value"]).strip().upper() == "A")},
        {"key": "drbfm_yes", "label": "DRBFM Có",
         "value": sum(int(g["count"]) for g in groups.get("drbfm", {}).get("groups", [])
                      if str(g["value"]).strip() == "Có")},
    ]
    return {
        "kind": "stats",
        "title": OVERVIEW_TITLE,
        "total": int(total),
        "truncated": bool(truncated),
        "note": TRUNCATED_NOTE if truncated else None,
        "kpis": kpis,
        "charts": [
            {"id": "waiting-by-department", "title": "Đang chờ theo công đoạn",
             "label_key": "value", "value_key": "count",
             "rows": _rows(groups.get("waiting_by_department", {}))},
            {"id": "waiting-by-step", "title": "Đang chờ theo bước",
             "label_key": "value", "value_key": "count",
             "rows": _rows({"groups": waiting_groups})},
        ],
        "limitations": [WAITING_NOTE],
    }

def start_turn() -> list[dict[str, Any]]:
    """Open an empty collector for the current turn (call in the thread that runs the graph)."""
    box: dict[str, Any] = {"views": [], "bytes": 0}
    _TURN.set(box)
    return box["views"]

def end_turn() -> None:
    _TURN.set(None)

def collect(view: dict[str, Any]) -> None:
    """Add a view to the open collector; no-op outside a turn.

    The export byte cap applies to the SUM over the turn's views: a view whose ``export_rows``
    would push the total over ``export.EXPORT_MAX_BYTES`` gets ``export_rows=None`` + ``EXPORT_NOTE``.
    """
    box = _TURN.get()
    if box is None:
        return
    rows = view.get("export_rows")
    if rows is not None:
        size = len(json.dumps(rows, ensure_ascii=False).encode("utf-8"))
        if box["bytes"] + size > export.EXPORT_MAX_BYTES:
            view = {**view, "export_rows": None, "export_note": export.EXPORT_NOTE}
        else:
            box["bytes"] += size
    box["views"].append(view)


VIEW_TOOLS = frozenset({"search_reports", "list_reports", "list_reports_by_step"})
CONDENSE_ROWS = 5
CONDENSE_HEAD = "Tìm thấy {total} báo cáo{shown} trong bảng bên dưới."
CONDENSE_SHOWN = ", hiển thị {n} dòng đầu"


def condense_source(executed: list[dict]) -> dict | None:
    """The one view result a condense may use, else None. Returns the result only when:
    every call in ``executed`` has tool in VIEW_TOOLS (any other tool, e.g. count_reports or
    get_report_detail, gives None), and exactly one of them has a dict result without "error"
    and with a non-empty "reports" list (the same gate that made a view: lookup._with_view
    ``if matched``, nodes._execute ``"error" not in result``). Two or more view results give
    None (no condense)."""
    source: dict | None = None
    for call in executed or []:
        if call.get("tool") not in VIEW_TOOLS:
            return None
        result = call.get("result")
        if isinstance(result, dict) and "error" not in result and result.get("reports"):
            if source is not None:
                return None
            source = result
    return source


def _flat(value) -> str:
    return re.sub(r"\s+", " ", _cell(value)).replace("|", "/").strip()


def condensed_answer(result: dict) -> str:
    """Head line + up to CONDENSE_ROWS rows of the view result, + TRUNCATED_NOTE when truncated.

    The head takes ``total`` (or ``matched`` for search_reports) and ``returned`` from the turn's
    tool result only; every cell goes through ``_flat`` so model/tool text cannot re-create a table.
    """
    total = result["total"] if "total" in result else result["matched"]
    shown = min(result.get("returned") or 0, VIEW_ROW_LIMIT)
    head = CONDENSE_HEAD.format(
        total=total, shown=CONDENSE_SHOWN.format(n=shown) if shown < total else "")
    lines = [head]
    for row in (result.get("reports") or [])[:CONDENSE_ROWS]:
        lines.append(
            f"- {_flat(row.get('report_id'))} ({_flat(row.get('manage_code'))}): "
            f"{_flat(row.get('changes'))}")
    if result.get("truncated"):
        lines.append(TRUNCATED_NOTE)
    return "\n".join(lines)
