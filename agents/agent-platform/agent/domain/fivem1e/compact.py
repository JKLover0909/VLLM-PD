"""Compact tool results for the LLM prompt (the full result stays in executed_tools)."""
from __future__ import annotations

import json
from typing import Any

MAX_ROWS = 15
ROW_FIELDS = (
    "report_id", "manage_code", "changes", "department_name", "change_type_name",
    "rank", "drbfm", "customer_report", "current_step",
)
SIMILAR_FIELDS = ROW_FIELDS + ("score", "matched_terms")
_ROW_LISTS = {"reports": ROW_FIELDS, "similar": SIMILAR_FIELDS}
_PLAIN_LISTS = ("departments", "change_types")


def _row(row: Any, keys: tuple[str, ...]) -> Any:
    if not isinstance(row, dict):
        return row
    return {k: row[k] for k in keys if k in row}


def compact_result(result: Any) -> Any:
    if not isinstance(result, dict):
        return result
    out = dict(result)
    for key, keys in _ROW_LISTS.items():
        rows = result.get(key)
        if isinstance(rows, list):
            out[key] = [_row(r, keys) for r in rows[:MAX_ROWS]]
            if len(rows) > MAX_ROWS:
                out[f"{key}_omitted"] = len(rows) - MAX_ROWS
    for key in _PLAIN_LISTS:
        rows = result.get(key)
        if isinstance(rows, list) and len(rows) > MAX_ROWS:
            out[key] = rows[:MAX_ROWS]
            out[f"{key}_omitted"] = len(rows) - MAX_ROWS
    if isinstance(result.get("source"), dict):
        out["source"] = _row(result["source"], ROW_FIELDS)
    return out


def compact_tool_message(name: str, result: Any) -> str:
    """JSON text of the ``role: tool`` message sent to the LLM for one tool result."""
    return json.dumps(compact_result(result), ensure_ascii=False, default=str)
