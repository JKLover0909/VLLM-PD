"""Các công cụ tra cứu báo cáo và danh mục trên hệ thống MES MKAC."""
from __future__ import annotations

import datetime as dt
import re
from typing import Any
from agent_core.resolution.temporal import resolve_relative_month
from ..client import ABNORMAL_KINDS, AbnormalClient
from ..domain import category_for
from ..labels import level_label, status_label, step_label
from ..models import make_direct_url, parse_step_data
from .. import rules
from .registry import tool

_ID_RE = re.compile(r"[A-Za-z0-9_./ -]{1,64}", re.ASCII)
_TEXT_RE = re.compile(r"[\w ./+-]{1,64}", re.UNICODE)
_PROGRESS_RE = re.compile(r"(\d{1,3})(%?)", re.ASCII)
_CATEGORIES = {"Q0202-06": "AB_PRODUCT_MKHC", "Q0202-07": "AB_MACHINE_MKHC"}
DEFAULT_LIMIT = 5
MAX_LIMIT = 100
_STATE_CLAUSES = {
    "dang_xu_ly": " <> '100%' ",
    "hoan_thanh": " = '100%' ",
    "tat_ca": " LIKE '%%' ",
}
_LEVEL_TARGETS = {
    "S": {"S"},
    "S-1": {"S-1"},
    "A": {"A"},
    "B": {"B-1", "B-2"},
    "B-1": {"B-1"},
    "B-2": {"B-2"},
    "C": {"C-1", "C-2"},
    "C1": {"C-1"},
    "C2": {"C-2"},
    "C-1": {"C-1"},
    "C-2": {"C-2"},
}


def _bad(field: str, value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        value = value[:80]
    return {"error": "BAD_ARGS", "field": field, "value": repr(value),
            "message": f"Giá trị '{field}' không hợp lệ"}


def _as_text(value: Any) -> str | None:
    """None -> ''; str as is; int/float (not bool) -> str; other types -> None (invalid)."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return value
    return None


def _progress_clause(progress: str) -> str | None:
    """SQL clause for Progress, or None if the value is not allowed."""
    p_val = progress.strip()
    if not p_val:
        return " LIKE '%%' "
    m = _PROGRESS_RE.fullmatch(p_val)
    if not m or int(m.group(1)) > 100:
        return None
    return f" = '{p_val}' " if m.group(2) else f" LIKE '%{p_val}%' "


def _clean_limit(limit: Any) -> int | None:
    """None -> DEFAULT_LIMIT; > MAX_LIMIT clamps; bool, non-numeric, < 1 -> None (invalid)."""
    if limit is None:
        return DEFAULT_LIMIT
    if isinstance(limit, bool):
        return None
    if isinstance(limit, str) and limit.isascii() and limit.isdigit():
        limit = int(limit)
    if not isinstance(limit, int) or limit < 1:
        return None
    return min(limit, MAX_LIMIT)


def _cond_text(field: str, key: str, value: Any, cond: dict[str, Any]) -> dict[str, Any] | None:
    """Add a validated substring filter; return an error dict on invalid input."""
    text = _as_text(value)
    if text is None:
        return _bad(field, value)
    v = text.strip()
    if v:
        if not _TEXT_RE.fullmatch(v):
            return _bad(field, value)
        cond[key] = v
    return None


def _period_bounds(period: str, now: dt.datetime) -> tuple[dt.date, dt.date] | None:
    """Resolve a named period to inclusive calendar dates using the tool clock."""
    key = str(period or "").strip().casefold()
    today = now.date()
    if key == "today":
        return today, today
    if key == "this_week":
        start = today - dt.timedelta(days=today.weekday())
        return start, start + dt.timedelta(days=6)
    if key in ("this_month", "last_month"):
        phrase = "tháng này" if key == "this_month" else "tháng trước"
        ym = resolve_relative_month(phrase, now)
        if not ym:
            return None
        year, month = (int(part) for part in ym.split("-"))
        start = dt.date(year, month, 1)
        next_month = dt.date(year + (month == 12), 1 if month == 12 else month + 1, 1)
        return start, next_month - dt.timedelta(days=1)
    if key == "this_year":
        return dt.date(today.year, 1, 1), dt.date(today.year, 12, 31)
    return None


def _date_condition(date_from: Any, date_to: Any, period: Any,
                    now: dt.datetime) -> tuple[dict | None, dict[str, Any]]:
    """Build fromDate/toDate (unix seconds); toDate is 23:59:59 of the end day."""
    lo = hi = None
    if period is not None and str(period).strip():
        bounds = _period_bounds(str(period), now)
        if bounds is None:
            return _bad("period", period), {}
        lo, hi = bounds
    for field, value, is_start in (("date_from", date_from, True), ("date_to", date_to, False)):
        if value in (None, ""):
            continue
        try:
            day = dt.date.fromisoformat(str(value).strip())
        except (ValueError, TypeError):
            return _bad(field, value), {}
        if is_start:
            lo = day
        else:
            hi = day
    if lo and hi and lo > hi:
        return _bad("date_from", date_from), {}
    cond: dict[str, Any] = {}
    if lo:
        cond["fromDate"] = int(dt.datetime.combine(lo, dt.time(0, 0, 0), tzinfo=now.tzinfo).timestamp())
    if hi:
        cond["toDate"] = int(dt.datetime.combine(hi, dt.time(23, 59, 59), tzinfo=now.tzinfo).timestamp())
    return None, cond


def _map_row(r: dict, abnormal: str) -> dict[str, Any]:
    fid = r.get("Form_Id", "")
    return {
        "form_id": fid,
        "lot_id": r.get("Lot_Id"),
        "product_id": r.get("Product_Id"),
        "abnormal_level": level_label(r.get("Abnormal_Level")),
        "status": status_label(r.get("Status")),
        "occur_department": r.get("Occur_Department"),
        "abnormal_finder": r.get("Abnormal_Finder"),
        "abnormal_phenomena": r.get("Abnormal_Phenomena"),
        "progress": r.get("Progress"),
        "current_step": r.get("Current_Step"),
        "step_name": step_label(r.get("Step_Name")),
        "approver_full_name": r.get("Full_Name"),
        "direct_url": make_direct_url(fid, abnormal),
    }


@tool(
    name="search_reports",
    description="Tìm kiếm/đếm báo cáo bất thường sản phẩm hoặc thiết bị. Lọc theo level, state, process, finder, owner, step, ngày/kỳ và máy. GỌI NGAY tool này với limit=5 khi người dùng muốn xem danh sách, hoặc nói 'bất kỳ', 'tiêu chí nào cũng được', 'mới nhất' mà không có điều kiện cụ thể.",
    parameters={
        "type": "object",
        "properties": {
            "form_id": {"type": "string", "description": "Mã báo cáo (ví dụ: Q0202-06-20261027-0007)"},
            "lot_id": {"type": "string", "description": "Mã lô sản phẩm"},
            "product_id": {"type": "string", "description": "Mã sản phẩm / mã hàng"},
            "level": {"type": "string", "description": "Cấp bất thường chính xác: S, S-1, A, B, B-1, B-2, C1, C2 (B gồm B-1 và B-2)"},
            "process": {"type": "string", "description": "Công đoạn phát sinh (khớp một phần, ví dụ AOI)"},
            "finder": {"type": "string", "description": "Người phát hiện (khớp một phần)"},
            "owner": {"type": "string", "description": "Người đang giữ duyệt / Full_Name (khớp một phần)"},
            "step": {"type": "string", "description": "Step_Name (khớp một phần)"},
            "date_from": {"type": "string", "description": "Từ ngày YYYY-MM-DD"},
            "date_to": {"type": "string", "description": "Đến ngày YYYY-MM-DD (tính đến 23:59:59)"},
            "period": {"type": "string", "description": "Kỳ có sẵn: today|this_week|this_month|last_month|this_year"},
            "state": {"type": "string", "description": "Trạng thái xử lý: dang_xu_ly|hoan_thanh|tat_ca (ưu tiên progress nếu có)"},
            "progress": {"type": "string", "description": "Tiến độ xử lý (ví dụ 100%, 56%, hoặc để trống)"},
            "machine_id": {"type": "string", "description": "Mã thiết bị; tự động dùng phân hệ thiết bị"},
            "machine_name": {"type": "string", "description": "Tên thiết bị; tự động dùng phân hệ thiết bị"},
            "abnormal": {"type": "string", "description": "Phân hệ: AB_PRODUCT_MKHC hoặc AB_MACHINE_MKHC (mặc định sản phẩm)"},
            "limit": {"type": "integer", "description": "Số dòng tối đa trả về (mặc định: 5)"},
        },
        "required": [],
    }
)
def search_reports(
    client: AbnormalClient,
    *,
    form_id: str | None = None,
    lot_id: str | None = None,
    product_id: str | None = None,
    level: str | None = None,
    process: str | None = None,
    finder: str | None = None,
    owner: str | None = None,
    step: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    period: str | None = None,
    state: str | None = None,
    progress: str | None = None,
    machine_id: str | None = None,
    machine_name: str | None = None,
    abnormal: str = "AB_PRODUCT_MKHC",
    limit: int = 5,
) -> dict[str, Any]:
    if not isinstance(abnormal, str) or abnormal not in ABNORMAL_KINDS:
        return _bad("abnormal", abnormal)
    clean_limit = _clean_limit(limit)
    if clean_limit is None:
        return _bad("limit", limit)

    cond: dict[str, Any] = {}
    for field, key, value in (("form_id", "Form_Id", form_id),
                              ("lot_id", "Lot_Id", lot_id),
                              ("product_id", "Product_Id", product_id)):
        text = _as_text(value)
        if text is None:
            return _bad(field, value)
        v = text.strip()
        if v:
            if not _ID_RE.fullmatch(v):
                return _bad(field, value)
            cond[key] = v

    for field, key, value in (("process", "Occur_Department", process),
                              ("finder", "Abnormal_Finder", finder),
                              ("owner", "Full_Name", owner),
                              ("step", "Step_Name", step),
                              ("machine_id", "Machine_Id", machine_id),
                              ("machine_name", "Machine_Name", machine_name)):
        err = _cond_text(field, key, value, cond)
        if err:
            return err

    p_text = _as_text(progress)
    if p_text is None:
        return _bad("progress", progress)
    if p_text.strip():
        clause = _progress_clause(p_text)
        if clause is None:
            return _bad("progress", progress)
    else:
        state_key = "" if state is None else str(state).strip().casefold()
        if state_key and state_key not in _STATE_CLAUSES:
            return _bad("state", state)
        clause = _STATE_CLAUSES.get(state_key, " LIKE '%%' ")
    cond["Progress"] = clause

    err, date_cond = _date_condition(date_from, date_to, period, rules.now())
    if err:
        return err
    cond.update(date_cond)

    if cond.get("Machine_Id") or cond.get("Machine_Name"):
        abnormal = "AB_MACHINE_MKHC"
    elif cond.get("Form_Id") and abnormal == "AB_PRODUCT_MKHC":
        abnormal = category_for(cond["Form_Id"])[1]

    targets: set[str] | None = None
    if level is not None and str(level).strip():
        targets = _LEVEL_TARGETS.get(str(level).strip().upper())
        if targets is None:
            return _bad("level", level)

    if targets is not None:
        # Backend cuts with Limit before any client-side filter: fetch up to the
        # fetch cap, filter exactly, then trim. `total` stays the filtered count.
        rows = client.list_reports(abnormal=abnormal, condition=cond, limit=MAX_LIMIT)
        matched = [r for r in rows if level_label(r.get("Abnormal_Level")) in targets]
        module_total = client.count_reports(abnormal=abnormal, condition=cond)
        truncated = module_total > MAX_LIMIT
        total = len(matched)
        shown = matched[:clean_limit]
    else:
        shown = client.list_reports(abnormal=abnormal, condition=cond, limit=clean_limit)
        total = client.count_reports(abnormal=abnormal, condition=cond)
        truncated = False

    filters: dict[str, Any] = {"abnormal": abnormal}
    for name, value in (("form_id", form_id), ("lot_id", lot_id), ("product_id", product_id),
                        ("level", level), ("process", process), ("finder", finder),
                        ("owner", owner), ("step", step), ("date_from", date_from),
                        ("date_to", date_to), ("period", period), ("state", state),
                        ("progress", progress), ("machine_id", machine_id),
                        ("machine_name", machine_name)):
        if value not in (None, ""):
            filters[name] = value

    return {
        "count": len(shown),
        "total": total,
        "truncated": truncated,
        "filters": filters,
        "reports": [_map_row(r, abnormal) for r in shown],
    }


@tool(
    name="get_report_detail",
    description="Lấy chi tiết toàn bộ các bước (từ B1 đến B7) của một báo cáo bất thường cụ thể bằng mã Form_Id, bao gồm dữ liệu form đã giải mã, tiến độ %, bước hiện tại và người đang giữ duyệt.",
    parameters={
        "type": "object",
        "properties": {
            "form_id": {"type": "string", "description": "Mã báo cáo bất thường (ví dụ: Q0202-06-20261027-0007)"},
            "category": {"type": "string", "description": "Loại biểu mẫu: 'Q0202-06' (sản phẩm) hoặc 'Q0202-07' (thiết bị)"},
        },
        "required": ["form_id"],
    }
)
def get_report_detail(
    client: AbnormalClient,
    form_id: str,
    category: str | None = None,
) -> dict[str, Any]:
    fid = (_as_text(form_id) or "").strip()
    if not _ID_RE.fullmatch(fid):
        return _bad("form_id", form_id)
    if category is None:
        category = category_for(fid)[0]
    if not isinstance(category, str) or category not in _CATEGORIES:
        return _bad("category", category)

    progress = None
    step_name = None
    status = None
    approver = None
    try:
        abn_type = "AB_PRODUCT_MKHC" if category == "Q0202-06" else "AB_MACHINE_MKHC"
        rows = client.list_reports(abnormal=abn_type, condition={"Form_Id": fid}, limit=1)
        if rows:
            progress = rows[0].get("Progress")
            step_name = step_label(rows[0].get("Step_Name"))
            status = status_label(rows[0].get("Status"))
            approver = rows[0].get("Full_Name")
    except Exception:
        pass

    detail = client.get_form(form_id=fid, category=category)
    decoded_form_data = detail.get("form_data") or {}
    parsed = parse_step_data(decoded_form_data)

    return {
        "form_id": detail.get("Form_Id"),
        "progress": progress,
        "current_step": detail.get("Current_Step"),
        "current_block": detail.get("Current_Block"),
        "step_name": step_name,
        "status": status,
        "approver_full_name": approver,
        "cell_id_grant_list_count": len(detail.get("Cell_Id_Grant_List") or []),
        "summary": parsed.get("b1_registration"),
        "raw_form_data_sample": {k: decoded_form_data[k] for k in list(decoded_form_data.keys())[:15]},
        "direct_url": make_direct_url(fid, "AB_PRODUCT_MKHC" if category == "Q0202-06" else "AB_MACHINE_MKHC"),
    }


@tool(
    name="lookup_process",
    description="Tra cứu danh mục 64 mã công đoạn sản xuất (AOI, Laser, Mạ, Exposure...) theo tên hoặc mã công đoạn.",
    parameters={
        "type": "object",
        "properties": {
            "keyword": {"type": "string", "description": "Từ khóa tìm kiếm tên hoặc mã công đoạn (ví dụ: AOI, Laser, Mạ, HMA04001)"},
        },
        "required": [],
    }
)
def lookup_process(client: AbnormalClient, keyword: str = "") -> dict[str, Any]:
    all_procs = client.get_processes()
    kw = (keyword or "").strip().lower()
    if not kw:
        return {"total": len(all_procs), "processes": all_procs[:15]}

    matched = []
    for p in all_procs:
        pid = str(p.get("Process_Id", "")).lower()
        pname = str(p.get("Process_Name", "")).lower()
        if kw in pid or kw in pname:
            matched.append(p)
    return {"total_matched": len(matched), "processes": matched}
