"""Deterministic read-only workflow selection for multi-part questions."""
from __future__ import annotations

import datetime as dt
import re

from agent_core.routing import finalize
from . import rules

READ_WHITELIST = frozenset({
    "search_machines", "get_machine_detail", "get_calibration_plan", "get_msa_plan", "get_overview",
    "find_person", "get_alert_recipients", "get_daily_digest", "list_departments",
    "get_stuck_items", "compare_groups", "get_department_profile", "get_executive_report", "get_urgent_actions", "get_workload_forecast", "search_docs"})
MAX_BRANCHES = 4
_WRITE = ("thêm", "tạo", "nhập", "phán định", "chuyển", "lưu trữ", "khôi phục", "kích hoạt",
          "sửa", "ghi", "soạn", "入力", "登録", "追加", "修正", "判定")
_CONJUNCTION = ("và", "rồi", "kèm")
_TIME_RE = re.compile(
    r"(?<!\w)(?:tháng\s+(?:\d{1,2}|này|trước|sau|qua|tới)"
    r"|năm\s+(?:\d{4}|này|trước|ngoái|sau|tới)"
    r"|tuần\s+(?:này|trước|sau|qua)"
    r"|ngày\s+\d{1,2}|quý\s+\d|hôm qua)(?!\w)"
)


def _has_unapplied_time(t: str, planned: list[dict]) -> bool:
    scrubbed = t
    tools = {s["tool"] for s in planned}
    if "get_calibration_plan" in tools:
        scrubbed = re.sub(r"(?<!\w)tháng\s+này(?!\w)", " ", scrubbed)
    if "get_msa_plan" in tools:
        scrubbed = re.sub(r"(?<!\w)năm\s+nay(?!\w)", " ", scrubbed)
    return bool(_TIME_RE.search(scrubbed))


def _has(text: str, keyword: str) -> bool:
    if re.search(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]", keyword):
        return keyword in text
    return bool(re.search(r"(?<!\w)" + re.escape(keyword) + r"(?!\w)", text))


def plan_workflow(text: str, linked: list[str], today: dt.date | None = None) -> list[dict] | None:
    t = text.lower()
    if any(_has(t, word) for word in _WRITE):
        return None
    is_ja = bool(re.search(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]", text))
    # 1. Executive report
    if any(_has(t, w) for w in ("báo cáo điều hành", "executive report", "エグゼクティブレポート")) or (_has(t, "báo cáo hiệu chuẩn") and not linked):
        args = {"language": "ja"} if is_ja else {}
        out = [{"tool": "get_executive_report", "args": args}]
        return None if _has_unapplied_time(t, out) else out
    # 2. Urgent actions
    if (any(_has(t, w) for w in ("việc khẩn cấp", "khẩn cấp", "escalate", "xử lý ngay", "緊急タスク"))) and not linked:
        args = {"language": "ja"} if is_ja else {}
        out = [{"tool": "get_urgent_actions", "args": args}]
        return None if _has_unapplied_time(t, out) else out
    # 3. Workload forecast
    if (any(_has(t, w) for w in ("dự báo tải", "dự báo 12 tháng", "load forecast", "負荷予測")) or _has(t, "dự báo")) and not linked:
        args = {"language": "ja"} if is_ja else {}
        out = [{"tool": "get_workload_forecast", "args": args}]
        return None if _has_unapplied_time(t, out) else out
    today = today or rules.now().date()
    details = len(linked) >= 2
    stuck = any(_has(t, word) for word in ("kẹt", "ùn ứ", "tồn đọng", "bị treo", "chưa xử lý xong")) \
        or (_has(t, "đang trễ") and not _has(t, "trễ hạn"))   # "trễ hạn" = quá hạn hiệu chuẩn, không phải việc kẹt
    compare = any(_has(t, word) for word in ("so sánh", "xếp hạng", "bộ phận nào nhiều", "ai nhiều",
                                             "ai đang phụ trách nhiều", "ai phụ trách nhiều"))
    topics = []
    if details:
        topics.extend({"tool": "get_machine_detail", "args": {"machine_id": m}} for m in linked[:4])
    if stuck:
        topics.append({"tool": "get_stuck_items", "args": {}})
    if compare and not details:
        by = "department" if _has(t, "bộ phận") else "pic" if any(_has(t, k) for k in ("ai", "pic", "người")) else "department"
        topics.append({"tool": "compare_groups", "args": {"by": by}})
    if _has(t, "tổng quan"):
        topics.append({"tool": "get_overview", "args": {}})
    if _has(t, "bản tin"):
        topics.append({"tool": "get_daily_digest", "args": {}})
    if _has(t, "quá hạn") or _has(t, "trễ hạn"):
        topics.append({"tool": "search_machines", "args": {"display_status": "Overdue"}})
    if any(_has(t, k) for k in ("sắp đến hạn", "sắp hết hạn")):
        topics.append({"tool": "search_machines", "args": {"due_within_days": 30}})
    if _has(t, "đang hiệu chuẩn"):
        topics.append({"tool": "search_machines", "args": {"display_status": "In progress"}})
    if _has(t, "kế hoạch hiệu chuẩn") and _has(t, "tháng này"):
        topics.append({"tool": "get_calibration_plan", "args": {"month": f"{today:%Y-%m}"}})
    if _has(t, "msa") and _has(t, "năm nay"):
        topics.append({"tool": "get_msa_plan", "args": {"year": today.year}})
    if not topics or not (details or stuck or compare or
                          (len(topics) >= 2 and ("," in t or any(_has(t, c) for c in _CONJUNCTION)))):
        return None
    conjunction = "," in t or any(_has(t, c) for c in _CONJUNCTION)
    if not conjunction:
        topics = [s for s in topics if s["tool"] in ("get_machine_detail", "get_stuck_items", "compare_groups", "get_executive_report", "get_urgent_actions", "get_workload_forecast")]
    res = finalize(topics, allowed=READ_WHITELIST, max_calls=MAX_BRANCHES)
    out = [{"tool": c.tool, "args": c.args} for c in res.calls]
    if not out or _has_unapplied_time(t, out):
        return None
    return out
