"""Follow-up resolution and report-id extraction for the 5M1E conversation context."""
from __future__ import annotations

import re
import unicodedata
from typing import Any

from agent_core.resolution import resolve_ordinals

from . import fields
from .compact import MAX_ROWS
from .guards import report_id
from .text import fold

MAX_ENTITIES = MAX_ROWS  # ordinals index the rows the model saw (compact.py)
SUMMARY_SYSTEM = (
    "Tóm tắt các lượt sau thành ghi chú sự kiện ngắn: báo cáo nào (mã báo cáo, mã quản lý), "
    "người dùng hỏi gì, kết quả chính, việc còn hỏi dở. Chỉ ghi điều có trong các lượt; "
    "không thêm số liệu hay mã mới."
)
FOLLOWUP_HINT = "[Hệ thống: báo cáo được nhắc tới = {report_id}]"
FOLLOWUP_ASK_HINT = (
    "[Hệ thống: không xác định được báo cáo người dùng nhắc tới. "
    "Hỏi lại người dùng muốn xem báo cáo nào{choices}; không gọi tool, không đoán mã.]"
)
SCOPE_HINT = (
    "[Hệ thống: Phạm vi lượt trước: {scope}. "
    "Nếu câu hỏi không nêu phạm vi khác, giữ phạm vi này.]"
)
CARRIED_HINT = "[Hệ thống: Đã áp dụng phạm vi lượt trước: {scope}; nêu rõ phạm vi này trong câu trả lời.]"
SCOPE_TOOLS = ("list_reports", "list_reports_by_step", "count_reports", "search_reports")
LIST_TOOLS = ("search_reports", "list_reports", "list_reports_by_step")
_SCOPE_STATUS = {"0": "chưa tới", "1": "đang chờ", "2": "đã xong", "3": "bỏ qua"}
_ORDINAL = re.compile(r"\b(?:bao cao|cai)\s+(?:thu|so)\s+(?:\d{1,2}|nhat|mot|hai|ba|bon|tu|nam|sau|bay|tam|chin|muoi)\b")
_EDGE = re.compile(r"\b(?:bao cao|cai)\s+(?:dau tien|cuoi cung)\b")
_DEMONSTRATIVE = re.compile(r"(?<!\w)(?:báo cáo|cái)\s+(?:đó|này|trên|kia|vừa rồi|vừa xong)(?!\w)")


def report_ids_from_output(output: Any) -> list[str]:
    """Report ids mentioned in one tool output, deduplicated, at most MAX_ENTITIES."""
    if not isinstance(output, dict):
        return []
    if output.get("found") is False:
        return []
    ids: list[str] = []
    if isinstance(output.get("reports"), list):
        ids = [item.get("report_id") for item in output["reports"]]
    elif isinstance(output.get("report"), dict):
        ids = [output["report"].get("report_id")]
    elif isinstance(output.get("source"), dict):
        ids = [output["source"].get("report_id")]
        ids += [m.get("report_id") for m in output.get("similar") or []]
    elif isinstance(output.get("report_id"), str):
        ids = [output["report_id"]]
    out: list[str] = []
    for rid in ids:
        if isinstance(rid, str) and rid and rid not in out:
            out.append(rid)
    return out[:MAX_ENTITIES]


def turn_entities(executed: list[dict[str, Any]]) -> list[str]:
    """Report ids to keep after a turn: ids of the last call that returned any.

    When that call is ``list_reports_by_step``, the ids of every ``list_reports_by_step`` call of
    the turn are merged in call order (D31 runs status 1 and 0 for one question). Deduped, at most
    MAX_ENTITIES.
    """
    last = None
    for call in executed:
        if report_ids_from_output(call.get("result")):
            last = call
    if last is None:
        return []
    calls = [c for c in executed if c.get("tool") == "list_reports_by_step"] \
        if last.get("tool") == "list_reports_by_step" else [last]
    out: list[str] = []
    for call in calls:
        for rid in report_ids_from_output(call.get("result")):
            if rid not in out:
                out.append(rid)
    return out[:MAX_ENTITIES]


def resolve_followup(text: str, entities: list[str]) -> tuple[str | None, bool]:
    """Resolve a follow-up phrase against kept report ids. Returns (report_id, ask)."""
    if report_id(text):
        return (None, False)
    folded = fold(text)
    if _ORDINAL.search(folded) or _EDGE.search(folded):
        got, out = resolve_ordinals(text, entities)
        return ((got[0], False) if not out and len(got) == 1 else (None, True))
    if _DEMONSTRATIVE.search(unicodedata.normalize("NFC", text).lower()):
        return ((entities[0], False) if len(entities) == 1 else (None, True))
    return (None, False)


def with_followup_hint(text: str, entities: list[str]) -> tuple[str, bool]:
    """Append a system hint line to the user text when it refers to earlier reports."""
    rid, ask = resolve_followup(text, entities)
    if rid:
        return (f"{text}\n{FOLLOWUP_HINT.format(report_id=rid)}", False)
    if ask:
        choices = f" (một trong: {', '.join(entities)})" if entities else ""
        return (f"{text}\n{FOLLOWUP_ASK_HINT.format(choices=choices)}", True)
    return (text, False)


def scope_from_calls(executed: list[dict[str, Any]]) -> dict[str, str]:
    """Filters of the turn's last successful list/count/search call; {} when none ran."""
    calls = [
        c for c in executed
        if c.get("tool") in SCOPE_TOOLS
        and not (isinstance(c.get("result"), dict) and "error" in c["result"])
    ]
    if not calls:
        return {}
    args = calls[-1].get("args") or {}
    scope: dict[str, str] = {}
    resolve = {"department": fields.department_codes, "change_type": fields.change_type_codes}
    for key in ("department", "rank", "change_type", "waiting_step"):
        value = str(args.get(key) or "").strip()
        if value:
            codes = resolve[key](value) if key in resolve else []
            scope[key] = codes[0] if len(codes) == 1 else value
    for key in ("drbfm", "customer_report"):
        if isinstance(args.get(key), bool):
            scope[key] = "có" if args[key] else "không"
    if calls[-1].get("tool") == "list_reports_by_step" and args.get("step_id") is not None:
        if sum(c.get("tool") == "list_reports_by_step" for c in calls) > 1:
            return scope
        scope["step_id"] = str(args["step_id"])
        scope["status"] = str(args.get("status") or "1")
    return scope


def _failed(call: dict[str, Any]) -> bool:
    return isinstance(call.get("result"), dict) and "error" in call["result"]


def next_scope(executed: list[dict[str, Any]]) -> dict[str, str] | None:
    """Scope to store after a turn; None keeps the old one (every list/count/search call failed)."""
    scoped = [c for c in executed if c.get("tool") in SCOPE_TOOLS]
    if scoped and all(_failed(c) for c in scoped):
        return None
    return scope_from_calls(executed)

def next_entities(executed: list[dict[str, Any]]) -> list[str] | None:
    """Entities to store after a turn: None keeps the old ones, [] clears them.

    Cleared when the turn's last successful list/search call (with every list_reports_by_step call
    of the turn when it is one, D31) found no report and no later call named one.
    """
    lists = [i for i, c in enumerate(executed) if c.get("tool") in LIST_TOOLS and not _failed(c)]
    if lists:
        k = lists[-1]
        last = executed[k]
        group = (
            [c for c in executed if c.get("tool") == "list_reports_by_step"]
            if last.get("tool") == "list_reports_by_step"
            else [last]
        )
        if not any(report_ids_from_output(c.get("result")) for c in group + executed[k + 1:]):
            return []
    return turn_entities(executed) or None


def scope_text(scope: dict[str, str]) -> str:
    """Vietnamese description of a scope, e.g. "bộ phận B01, hạng A"; "" when empty."""
    parts = []
    if scope.get("department"):
        parts.append(f"bộ phận {scope['department']}")
    if scope.get("rank"):
        parts.append(f"hạng {scope['rank']}")
    if scope.get("change_type"):
        parts.append(f"loại thay đổi {scope['change_type']}")
    if scope.get("waiting_step"):
        parts.append(f"đang chờ bước {scope['waiting_step']}")
    if scope.get("step_id"):
        parts.append(f"{_SCOPE_STATUS.get(scope.get('status', '1'), 'đang chờ')} bước {scope['step_id']}")
    if scope.get("drbfm"):
        parts.append(f"DRBFM {scope['drbfm']}")
    if scope.get("customer_report"):
        parts.append(f"báo khách hàng {scope['customer_report']}")
    return ", ".join(parts)


def carried_hint(scope: dict[str, str]) -> str:
    """Hint line for a routed turn that used the previous scope; names, not codes (prompt rule 9)."""
    named = dict(scope)
    if named.get("department") in fields.DEPARTMENTS:
        named["department"] = fields.DEPARTMENTS[named["department"]]
    if named.get("change_type") in fields.CHANGE_TYPES:
        named["change_type"] = fields.CHANGE_TYPES[named["change_type"]]
    return CARRIED_HINT.format(scope=scope_text(named))


def with_scope_hint(text: str, scope: dict[str, str] | None) -> str:
    """Append the previous turn's filter scope to the user text; unchanged when there is none."""
    described = scope_text(scope or {})
    return f"{text}\n{SCOPE_HINT.format(scope=described)}" if described else text
