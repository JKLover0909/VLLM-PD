"""Deterministic follow-up pills for the 5M1E Agent (no LLM, read-only suggestions)."""
from __future__ import annotations

import re
from typing import Any

MAX_PILLS = 3
_REPORT_ID = re.compile(r"^PCB_5M1E_\d{8}_\d{4}$")


def _rid(call: dict[str, Any]) -> str | None:
    """Extract the first valid report id from a call's result, in priority order."""
    result = call.get("result")
    if not isinstance(result, dict):
        return None

    report = result.get("report")
    candidates: list[Any] = []
    if isinstance(report, dict):
        candidates.append(report.get("report_id"))

    source = result.get("source")
    if isinstance(source, dict):
        candidates.append(source.get("report_id"))

    candidates.append(result.get("report_id"))

    reports = result.get("reports")
    if isinstance(reports, list) and reports and isinstance(reports[0], dict):
        candidates.append(reports[0].get("report_id"))

    for candidate in candidates:
        if isinstance(candidate, str) and _REPORT_ID.fullmatch(candidate):
            return candidate
    return None


def build_pills(calls: list[dict[str, Any]]) -> list[str]:
    """Build follow-up pills from the executed tool calls of a single turn."""
    valid: list[dict[str, Any]] = []
    for call in calls:
        result = call.get("result")
        if not isinstance(result, dict):
            continue
        if result.get("error"):
            continue
        if result.get("found") is False:
            continue
        valid.append(call)

    if not valid:
        return []

    main = valid[-1]
    tool = main.get("tool")
    rid = _rid(main)

    if tool == "get_report_detail":
        pills = [
            f"Mốc thời gian báo cáo {rid}",
            f"Báo cáo tương tự {rid}",
            f"Tra cứu mã bộ phận và loại thay đổi của báo cáo {rid}",
        ] if rid else []
    elif tool == "get_report_timeline":
        pills = [f"Chi tiết báo cáo {rid}", f"Báo cáo tương tự {rid}"] if rid else []
    elif tool in ("find_similar_report", "get_report_codes"):
        pills = [f"Chi tiết báo cáo {rid}", f"Mốc thời gian báo cáo {rid}"] if rid else []
    elif tool in ("search_reports", "list_reports", "list_reports_by_step"):
        result = main.get("result")
        reports = result.get("reports") if isinstance(result, dict) else None
        first = reports[0] if isinstance(reports, list) and reports else None
        list_rid = first.get("report_id") if isinstance(first, dict) else None
        if isinstance(list_rid, str) and _REPORT_ID.fullmatch(list_rid):
            rid = list_rid
        else:
            rid = None
        pills = [f"Chi tiết báo cáo {rid}", f"Mốc thời gian báo cáo {rid}"] if rid else []
    else:
        pills = []

    return list(dict.fromkeys(pills))[:MAX_PILLS]
