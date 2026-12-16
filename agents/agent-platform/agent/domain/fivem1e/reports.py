"""Pure helpers for 5M1E report data: search, filters, counts and step progress."""
from __future__ import annotations

from collections import Counter
from typing import Any

from agent_core.retrieval.bm25 import BM25Index, tokenize

from . import fields
from .text import fold

STATUS_NOT_REACHED = "0"
STATUS_WAITING = "1"
STATUS_DONE = "2"
STATUS_SKIPPED = "3"

UNKNOWN_NOTE = "Người duyệt: Chưa có thông tin."

_GROUP_BY = (
    "rank", "drbfm", "customer_report", "waiting_step",
    "department", "change_type",
)

TIMELINE_FIELDS = (
    ("Release_Date", "Ngày phát hành"),
    ("Meeting_5m1e", "Ngày họp 5M1E"),
    ("Date_Send", "Ngày gửi"),
    ("Date_Approve", "Ngày duyệt"),
    ("Date_Removal", "Ngày gỡ"),
    ("Release_Status", "Trạng thái phát hành"),
)
TIMELINE_NOTE = (
    "API chỉ có các mốc cấp báo cáo; không có thời điểm từng bước "
    "(bước chỉ có Step_Id và Status)."
)

_STATUS_ALIASES = {
    "0": "0",
    "not_reached": "0",
    "chua toi": "0",
    "1": "1",
    "waiting": "1",
    "dang cho": "1",
    "2": "2",
    "done": "2",
    "da xong": "2",
    "xong": "2",
    "3": "3",
    "skipped": "3",
    "bo qua": "3",
}


def step_id(value: Any) -> str:
    """Normalise a step id to two digits: 1, '1', '01' -> '01'."""
    raw = str(value or "").strip()
    if raw.isdigit():
        return f"{int(raw):02d}"
    return raw


def _text(row: dict, key: str) -> str:
    return str(row.get(key) or "")


def drbfm_label(value: Any) -> str:
    folded = fold(value)
    if folded.startswith("co"):
        return "Có"
    if folded.startswith("khong"):
        return "Không"
    return str(value or "")


def customer_label(value: Any) -> str:
    raw = str(value).strip()
    if raw == "1":
        return "Có"
    if raw == "0":
        return "Không"
    return raw


def _drbfm_filter(value: Any) -> str:
    if isinstance(value, bool):
        return "Có" if value else "Không"
    folded = fold(value)
    if folded in ("co", "yes", "true", "1"):
        return "Có"
    if folded in ("khong", "no", "false", "0"):
        return "Không"
    return drbfm_label(value)


def _customer_filter(value: Any) -> str:
    if isinstance(value, bool):
        return "Có" if value else "Không"
    folded = fold(value)
    if folded in ("co", "yes", "true", "1"):
        return "Có"
    if folded in ("khong", "no", "false", "0"):
        return "Không"
    return customer_label(value)


def progress(report: dict) -> dict:
    """Summarise the 30 steps: waiting, done, skipped, not reached."""
    steps = list(report.get("Process") or [])
    ordered = []
    for index, step in enumerate(steps):
        sid = step_id(step.get("Step_Id"))
        key = (0, int(sid), index) if sid.isdigit() else (1, 0, index)
        ordered.append((key, sid, str(step.get("Status") or "").strip()))
    ordered.sort(key=lambda item: item[0])

    waiting, done, skipped, not_reached = [], [], [], []
    for _, sid, status in ordered:
        if status == STATUS_WAITING:
            waiting.append(sid)
        elif status == STATUS_DONE:
            done.append(sid)
        elif status == STATUS_SKIPPED:
            skipped.append(sid)
        else:
            not_reached.append(sid)

    return {
        "current_step": waiting[0] if waiting else None,
        "waiting_steps": waiting,
        "done_steps": done,
        "skipped_steps": skipped,
        "not_reached_steps": not_reached,
        "total_steps": len(ordered),
    }


def summarize(report: dict) -> dict:
    p = progress(report)
    department = _text(report, "Department")
    change_type = _text(report, "Change_Type")
    return {
        "report_id": _text(report, "Report_Id"),
        "manage_code": _text(report, "Manage_Code"),
        "changes": _text(report, "Changes"),
        "reason": _text(report, "Reason"),
        "description": _text(report, "Description"),
        "department_name": fields.department_name(department),
        "process_name": fields.department_name(department),
        "change_type_name": fields.change_type_name(change_type),
        "rank": _text(report, "Report_Rank"),
        "drbfm": drbfm_label(report.get("Is_Drbfm")),
        "customer_report": customer_label(report.get("Is_Regischanging_Customer")),
        "release_date": _text(report, "Release_Date"),
        "meeting_5m1e": _text(report, "Meeting_5m1e"),
        "handle_status": _text(report, "Handle_Status"),
        "current_step": p["current_step"],
        "total_steps": p["total_steps"],
    }


def summary_facts(row: dict) -> dict:
    """summarize(row) minus the release/handle fields, plus step lists, counts and filled dates."""
    p = progress(row)
    facts = summarize(row)
    for key in ("release_date", "meeting_5m1e", "handle_status"):
        facts.pop(key, None)
    facts.update({
        "done_steps": p["done_steps"],
        "done_count": len(p["done_steps"]),
        "skipped_steps": p["skipped_steps"],
        "skipped_count": len(p["skipped_steps"]),
        "not_reached_steps": p["not_reached_steps"],
        "not_reached_count": len(p["not_reached_steps"]),
        "total_steps": p["total_steps"],
        "dates": [
            {"label": label, "value": _text(row, field)}
            for field, label in TIMELINE_FIELDS
            if field != "Release_Status" and _text(row, field)
        ],
    })
    return facts


def compare_facts(rows: list[dict]) -> dict:
    """Side-by-side summary facts plus code-built done-step comparison for 2-4 reports."""
    facts = [summary_facts(row) for row in rows]
    done_sets = [set(item["done_steps"]) for item in facts]
    common_done = sorted(set.intersection(*done_sets)) if done_sets else []
    only_done = {
        item["report_id"]: sorted(set(item["done_steps"]) - set(common_done))
        for item in facts
    }
    return {
        "reports": facts,
        "step_diff": {
            "common_done_steps": common_done,
            "common_done_count": len(common_done),
            "only_done_by_report": only_done,
        },
    }


def detail(report: dict) -> dict:
    out = summarize(report)
    out.update({
        "applicable_product_code": _text(report, "Applicable_Product_Code"),
        "release_status": _text(report, "Release_Status"),
        "first_30_lots": _text(report, "First_30_Lots"),
        "progress": progress(report),
        "note": UNKNOWN_NOTE,
    })
    return out


def _ordered(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda row: fold(_text(row, "Report_Id")), reverse=True)


def search_reports(rows: list[dict], keyword: str = "", limit: int = 10) -> list[dict]:
    """Search report id, manage code and free text; newest first."""
    size = max(1, int(limit or 10))
    needle = fold(keyword)
    if not needle:
        return _ordered(rows)[:size]

    exact = [
        row for row in rows
        if needle == fold(_text(row, "Report_Id"))
        or needle == fold(_text(row, "Manage_Code"))
    ]
    if exact:
        return _ordered(exact)[:size]

    def haystack(row: dict) -> str:
        return fold(" | ".join([
            *(_text(row, key) for key in ("Report_Id", "Manage_Code", "Changes", "Description", "Reason")),
            fields.department_name(_text(row, "Department")),
            fields.change_type_name(_text(row, "Change_Type")),
        ]))

    return _ordered([row for row in rows if needle in haystack(row)])[:size]


def filter_reports(
    rows: list[dict],
    rank: str = "",
    drbfm: Any = None,
    customer_report: Any = None,
    waiting_step: Any = None,
    department: str = "",
    change_type: str = "",
    waiting: bool | None = None,
) -> list[dict]:
    out = []
    for row in rows:
        if rank and fold(_text(row, "Report_Rank")) != fold(rank):
            continue
        if department and not fields.matches_department(row.get("Department"), department):
            continue
        if change_type and not fields.matches_change_type(row.get("Change_Type"), change_type):
            continue
        if drbfm is not None and drbfm_label(row.get("Is_Drbfm")) != _drbfm_filter(drbfm):
            continue
        if customer_report is not None and (
            customer_label(row.get("Is_Regischanging_Customer")) != _customer_filter(customer_report)
        ):
            continue
        if waiting_step not in (None, "") and progress(row)["current_step"] != step_id(waiting_step):
            continue
        if waiting is not None and (progress(row)["current_step"] is not None) != waiting:
            continue
        out.append(row)
    return out


def _groups(counter: Counter) -> list[dict]:
    return [
        {"value": value, "count": count}
        for value, count in sorted(counter.items(), key=lambda item: (-item[1], item[0]))
    ]


def count_reports(rows: list[dict], group_by: str) -> dict:
    """Count reports grouped by rank, drbfm, customer_report or waiting_step."""
    if group_by not in _GROUP_BY:
        raise ValueError(f"group_by phải là một trong {_GROUP_BY}")

    counter: Counter = Counter()
    for row in rows:
        if group_by == "rank":
            value = _text(row, "Report_Rank") or "(trống)"
        elif group_by == "drbfm":
            value = drbfm_label(row.get("Is_Drbfm")) or "(trống)"
        elif group_by == "customer_report":
            value = customer_label(row.get("Is_Regischanging_Customer")) or "(trống)"
        elif group_by == "department":
            value = fields.department_name(_text(row, "Department")) or "(trống)"
        elif group_by == "change_type":
            value = fields.change_type_name(_text(row, "Change_Type")) or "(trống)"
        else:
            value = progress(row)["current_step"] or "Không có bước chờ"
        counter[value] += 1

    if group_by == "waiting_step":
        groups = [
            {"value": value, "count": count}
            for value, count in sorted(
                counter.items(),
                key=lambda item: (0, int(item[0])) if item[0].isdigit() else (1, 0),
            )
        ]
    else:
        groups = _groups(counter)

    return {"group_by": group_by, "total": len(rows), "groups": groups}


def normalize_status(value: Any) -> str:
    """Accept 0-3 or English/Vietnamese status names."""
    key = fold(value)
    if key in _STATUS_ALIASES:
        return _STATUS_ALIASES[key]
    raise ValueError("status phải là 0, 1, 2, 3 hoặc waiting/done/skipped")


def timeline(report: dict) -> dict:
    """Report-level dates only; the API has no per-step timestamps."""
    return {
        "report_id": _text(report, "Report_Id"),
        "manage_code": _text(report, "Manage_Code"),
        "events": [
            {
                "field": field,
                "label": label,
                "value": report.get(field) or None,
            }
            for field, label in TIMELINE_FIELDS
        ],
        "note": TIMELINE_NOTE,
    }


def filter_reports_by_step(rows: list[dict], step_id_value: Any, status: Any = "1") -> list[dict]:
    """Reports that have ``step`` at ``status`` (0 not reached, 1 waiting, 2 done, 3 skipped)."""
    sid = step_id(step_id_value)
    if not sid.isdigit() or not 1 <= int(sid) <= 30:
        raise ValueError("step phải nằm trong khoảng 1-30")
    wanted = normalize_status(status)

    out = []
    for row in rows:
        for step in row.get("Process") or []:
            if (
                step_id(step.get("Step_Id")) == sid
                and str(step.get("Status") or "").strip() == wanted
            ):
                out.append(row)
                break
    return _ordered(out)


def _similar_text(row: dict) -> str:
    parts = [
        _text(row, "Changes"),
        _text(row, "Reason"),
        _text(row, "Description"),
    ]
    product = _text(row, "Applicable_Product_Code")
    if fold(product) not in ("", "all"):
        parts.append(product)
    return " ".join(parts)


def similar_reports(rows: list[dict], report_id: str, limit: int = 5) -> tuple[dict | None, list[dict]]:
    """Rank reports by shared keywords with the source (BM25, accent-insensitive)."""
    needle = fold(report_id)
    sources = [
        row for row in rows
        if needle == fold(_text(row, "Report_Id"))
        or needle == fold(_text(row, "Manage_Code"))
    ]
    if not sources:
        return None, []
    sources.sort(key=lambda row: fold(_text(row, "Report_Id")), reverse=True)
    source = sources[0]

    documents = [tokenize(fold(_similar_text(row))) for row in rows]
    index = BM25Index().fit(documents)
    source_index = next(
        (i for i, row in enumerate(rows) if row is source),
        None,
    )
    if source_index is None:
        source_index = next(
            (i for i, row in enumerate(rows) if fold(_text(row, "Report_Id")) == fold(_text(source, "Report_Id"))),
            0,
        )

    size = max(1, min(int(limit or 5), 10))
    hits = index.score(documents[source_index], limit=size + 1)
    matches = []
    for hit in hits:
        if hit.index == source_index:
            continue
        if hit.matched < 3:
            continue
        row = rows[hit.index]
        shared = sorted(set(documents[source_index]) & set(documents[hit.index]))[:8]
        matches.append({
            **summarize(row),
            "score": round(hit.score, 3),
            "matched_terms": shared,
        })
        if len(matches) >= size:
            break
    return source, matches
