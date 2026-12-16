"""Read-only lookup tools for 5M1E reports."""
from __future__ import annotations

from typing import Any

from .. import fields, reports, views
from ..client import Fivem1eClient
from ..reports import fold
from .registry import tool

_GROUP_ALIASES = {
    "rank": "rank",
    "hang": "rank",
    "drbfm": "drbfm",
    "customer": "customer_report",
    "customer_report": "customer_report",
    "khach hang": "customer_report",
    "bao khach hang": "customer_report",
    "waiting_step": "waiting_step",
    "buoc": "waiting_step",
    "buoc dang cho": "waiting_step",
    "department": "department",
    "phong ban": "department",
    "bo phan": "department",
    "change_type": "change_type",
    "change type": "change_type",
    "loai thay doi": "change_type",
}


def _group_by(value: str) -> str:
    return _GROUP_ALIASES.get(fold(value), value)


def _load(client: Fivem1eClient) -> tuple[list[dict], bool]:
    return client.load_reports()


def _with_view(result: dict[str, Any], title: str, matched: list[dict], truncated: bool) -> dict[str, Any]:
    """Add ``_view``: export = ALL matched rows (not the tool's ``limit``), shown rows = the rows the
    model sees (``min(len(result["reports"]), VIEW_ROW_LIMIT)``). No view for zero rows."""
    if matched:
        result["_view"] = views.report_table(
            title, [reports.summarize(row) for row in matched], len(matched), truncated,
            show=len(result["reports"]))
    return result


@tool(
    name="search_reports",
    description=(
        "Tìm báo cáo 5M1E theo mã báo cáo (Report_Id), mã quản lý (Manage_Code) hoặc từ khoá "
        "trong nội dung thay đổi/mô tả/lý do. Không phân biệt hoa thường và không dấu. "
        "Gọi tool này khi người dùng muốn tìm hoặc xem danh sách báo cáo; từ khoá rỗng trả "
        "các báo cáo mới nhất trước."
    ),
    parameters={
        "type": "object",
        "properties": {
            "keyword": {
                "type": "string",
                "description": "Mã báo cáo, mã quản lý hoặc từ khoá nội dung. Để trống để lấy báo cáo mới nhất.",
            },
            "limit": {
                "type": "integer",
                "description": "Số báo cáo tối đa trả về (mặc định 10).",
            },
        },
        "required": [],
    },
)
def search_reports(
    client: Fivem1eClient,
    keyword: str = "",
    limit: int = 10,
) -> dict[str, Any]:
    rows, truncated = _load(client)
    matched = reports.search_reports(rows, keyword, limit=len(rows) or 1)
    shown = matched[: max(1, int(limit or 10))]
    return _with_view({
        "matched": len(matched),
        "returned": len(shown),
        "truncated": truncated,
        "reports": [reports.summarize(row) for row in shown],
    }, views.SEARCH_TITLE, matched, truncated)


@tool(
    name="get_report_detail",
    description=(
        "Xem chi tiết một báo cáo 5M1E và tiến độ 30 bước: bước đang chờ, các bước đã xong, "
        "các bước bị bỏ qua và các bước chưa tới. Truyền mã báo cáo hoặc mã quản lý."
    ),
    parameters={
        "type": "object",
        "properties": {
            "report_id": {
                "type": "string",
                "description": "Mã báo cáo (ví dụ PCB_5M1E_20251216_0119) hoặc mã quản lý (ví dụ HB-C04-2512-01).",
            },
        },
        "required": ["report_id"],
    },
)
def get_report_detail(client: Fivem1eClient, report_id: str) -> dict[str, Any]:
    rows, truncated = _load(client)
    needle = fold(report_id)
    found = [
        row for row in rows
        if needle == fold(row.get("Report_Id")) or needle == fold(row.get("Manage_Code"))
    ]
    if not found:
        return {
            "found": False,
            "report_id": report_id,
            "message": f"Không tìm thấy báo cáo {report_id} trong dữ liệu người dùng được xem.",
            "truncated": truncated,
        }
    found.sort(key=lambda row: fold(row.get("Report_Id")), reverse=True)
    return {
        "found": True,
        "truncated": truncated,
        "report": reports.detail(found[0]),
    }


@tool(
    name="get_report_timeline",
    description=(
        "Xem các mốc thời gian cấp báo cáo: ngày phát hành, ngày họp 5M1E, ngày gửi, "
        "ngày duyệt, ngày gỡ và trạng thái phát hành. API không có thời điểm từng bước."
    ),
    parameters={
        "type": "object",
        "properties": {
            "report_id": {
                "type": "string",
                "description": "Mã báo cáo hoặc mã quản lý.",
            },
        },
        "required": ["report_id"],
    },
)
def get_report_timeline(client: Fivem1eClient, report_id: str) -> dict[str, Any]:
    rows, truncated = _load(client)
    needle = fold(report_id)
    found = [
        row for row in rows
        if needle == fold(row.get("Report_Id")) or needle == fold(row.get("Manage_Code"))
    ]
    if not found:
        return {
            "found": False,
            "report_id": report_id,
            "message": f"Không tìm thấy báo cáo {report_id} trong dữ liệu người dùng được xem.",
            "truncated": truncated,
        }
    found.sort(key=lambda row: fold(row.get("Report_Id")), reverse=True)
    return {"found": True, "truncated": truncated, **reports.timeline(found[0])}


@tool(
    name="list_reports_by_step",
    description=(
        "Liệt kê báo cáo theo một bước 1-30 và trạng thái: 0 chưa tới, 1 đang chờ, "
        "2 đã xong, 3 bỏ qua. Mặc định lọc bước đang chờ (status=1)."
    ),
    parameters={
        "type": "object",
        "properties": {
            "step_id": {
                "type": "integer",
                "description": "Số bước từ 1 đến 30.",
            },
            "status": {
                "type": "string",
                "description": "0 chưa tới, 1 đang chờ, 2 đã xong, 3 bỏ qua. Mặc định 1.",
            },
            "limit": {
                "type": "integer",
                "description": "Số báo cáo tối đa trả về (mặc định 20).",
            },
        },
        "required": ["step_id"],
    },
)
def list_reports_by_step(
    client: Fivem1eClient,
    step_id: int,
    status: str = "1",
    limit: int = 20,
) -> dict[str, Any]:
    rows, truncated = _load(client)
    matched = reports.filter_reports_by_step(rows, step_id, status)
    shown = matched[: max(1, int(limit or 20))]
    sid, wanted = reports.step_id(step_id), reports.normalize_status(status)
    return _with_view({
        "step_id": reports.step_id(step_id),
        "status": reports.normalize_status(status),
        "total": len(matched),
        "returned": len(shown),
        "truncated": truncated,
        "reports": [reports.summarize(row) for row in shown],
    }, views.step_title(sid, wanted), matched, truncated)


@tool(
    name="find_similar_report",
    description=(
        "Tìm các báo cáo có nội dung thay đổi/lý do/mô tả tương tự một báo cáo nguồn. "
        "Xếp hạng theo trùng từ khoá, không phân biệt hoa thường/dấu; chỉ trả báo cáo có "
        "ít nhất 3 từ khoá chung. Đây là tương đồng từ khoá, không phải kết luận chuyên môn."
    ),
    parameters={
        "type": "object",
        "properties": {
            "report_id": {
                "type": "string",
                "description": "Mã báo cáo nguồn hoặc mã quản lý.",
            },
            "limit": {
                "type": "integer",
                "description": "Số báo cáo tương tự tối đa trả về (mặc định 5).",
            },
        },
        "required": ["report_id"],
    },
)
def find_similar_report(
    client: Fivem1eClient,
    report_id: str,
    limit: int = 5,
) -> dict[str, Any]:
    rows, truncated = _load(client)
    source, matches = reports.similar_reports(rows, report_id, limit)
    if source is None:
        return {
            "found": False,
            "report_id": report_id,
            "message": f"Không tìm thấy báo cáo {report_id} trong dữ liệu người dùng được xem.",
            "truncated": truncated,
        }
    return {
        "found": True,
        "source": reports.summarize(source),
        "similar": matches,
        "truncated": truncated,
        "note": "Tương đồng theo từ khoá trong nội dung thay đổi/lý do/mô tả; không phải kết luận chuyên môn.",
    }


_FILTER_FIELDS = (
    ("department", "bộ phận", fields.department_codes, fields.DEPARTMENTS, "lookup_department"),
    ("change_type", "loại thay đổi", fields.change_type_codes, fields.CHANGE_TYPES, "lookup_change_type"),
)


def _ambiguous(department: str, change_type: str) -> dict[str, Any] | None:
    """AMBIGUOUS_FILTER when a department or change-type keyword names more than one code (D30)."""
    for field, label, codes, table, _ in _FILTER_FIELDS:
        value = department if field == "department" else change_type
        hits = codes(value) if value else []
        if len(hits) > 1:
            names = "; ".join(table[code] for code in hits)
            return {
                "error": "AMBIGUOUS_FILTER",
                "field": field,
                "message": (f'"{value}" khớp nhiều {label}: {names}. '
                            f"Hỏi lại người dùng muốn {label} nào, nêu bằng tên (không nêu mã); "
                            "sau đó gọi lại với tên đầy đủ hoặc mã trong candidates."),
                "candidates": [{"code": code, "name": table[code]} for code in hits],
            }
    return None


def _filter_note(department: str, change_type: str, total: int) -> str | None:
    """D30: a keyword that names no catalogue entry and matched no row gets an explicit note."""
    if total:
        return None
    for field, label, codes, _, lookup in _FILTER_FIELDS:
        value = department if field == "department" else change_type
        if value and not codes(value):
            return f'Không có {label} "{value}" trong danh mục; kiểm tra lại tên bằng {lookup}.'
    return None


@tool(
    name="list_reports",
    description=(
        "Liệt kê báo cáo 5M1E theo hạng, DRBFM, có báo khách hàng hay không, hoặc theo bước đang chờ. "
        "Trả về tổng số báo cáo khớp và danh sách rút gọn."
    ),
    parameters={
        "type": "object",
        "properties": {
            "rank": {"type": "string", "description": "Hạng báo cáo, ví dụ A hoặc B. Để trống nếu không lọc."},
            "drbfm": {"type": "boolean", "description": "true nếu báo cáo có DRBFM, false nếu không. Bỏ trống nếu không lọc."},
            "customer_report": {"type": "boolean", "description": "true nếu có báo khách hàng, false nếu không. Bỏ trống nếu không lọc."},
            "waiting_step": {"type": "string", "description": "Số bước đang chờ, từ 01 đến 30. Bỏ trống nếu không lọc."},
            "department": {"type": "string", "description": "Mã hoặc tên bộ phận, ví dụ C04 hoặc Ép. Bỏ trống nếu không lọc."},
            "change_type": {"type": "string", "description": "Mã hoặc tên loại thay đổi, ví dụ 2 hoặc Thiết bị. Bỏ trống nếu không lọc."},
            "limit": {"type": "integer", "description": "Số báo cáo tối đa trả về (mặc định 20)."},
        },
        "required": [],
    },
)
def list_reports(
    client: Fivem1eClient,
    rank: str = "",
    drbfm: bool | None = None,
    customer_report: bool | None = None,
    waiting_step: str = "",
    department: str = "",
    change_type: str = "",
    limit: int = 20,
) -> dict[str, Any]:
    ambiguous = _ambiguous(department, change_type)
    if ambiguous:
        return ambiguous
    rows, truncated = _load(client)
    matched = reports.filter_reports(
        rows,
        rank=rank,
        drbfm=drbfm,
        customer_report=customer_report,
        waiting_step=waiting_step,
        department=department,
        change_type=change_type,
    )
    shown = matched[: max(1, int(limit or 20))]
    result: dict[str, Any] = {
        "total": len(matched),
        "returned": len(shown),
        "truncated": truncated,
        "reports": [reports.summarize(row) for row in shown],
    }
    note = _filter_note(department, change_type, len(matched))
    if note:
        result["filter_note"] = note
    return _with_view(result, views.LIST_TITLE, matched, truncated)


WAITING_NOTE = (
    "Dữ liệu chỉ có trạng thái bước (đang chờ), không có thời điểm bắt đầu chờ; "
    "không xác định được báo cáo nào bị kẹt hay đã chờ bao lâu."
)


def _bad_args(message: str) -> dict[str, Any]:
    return {"error": "BAD_ARGS", "message": message}


def _flag(value: Any) -> bool | None:
    """None, a bool, or the strings "true"/"false" (any case) -> None/bool; anything else raises ValueError."""
    if value is None or isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "false"):
        return text == "true"
    raise ValueError(value)


@tool(
    name="count_reports",
    description=(
        "Đếm báo cáo 5M1E theo nhóm, có thể lọc trước khi nhóm. group_by: rank, drbfm, "
        "customer_report, waiting_step, department, change_type. Bộ lọc giống list_reports, "
        "thêm waiting=true (chỉ báo cáo đang chờ ở một bước) và waiting=false (chỉ báo cáo "
        "không còn bước chờ, ứng tab Done trên web). Dùng MỘT lần gọi cho câu như "
        "'công đoạn (Department) nào có nhiều báo cáo đang chờ' (group_by=department, "
        "waiting=true); không gọi list_reports cho từng bước."
    ),
    parameters={
        "type": "object",
        "properties": {
            "group_by": {
                "type": "string",
                "enum": ["rank", "drbfm", "customer_report", "waiting_step", "department", "change_type"],
                "description": "Trường cần nhóm để đếm.",
            },
            "rank": {"type": "string", "description": "Hạng báo cáo, ví dụ A hoặc B. Để trống nếu không lọc."},
            "drbfm": {"type": "boolean", "description": "true nếu báo cáo có DRBFM, false nếu không. Bỏ trống nếu không lọc."},
            "customer_report": {"type": "boolean", "description": "true nếu có báo khách hàng, false nếu không. Bỏ trống nếu không lọc."},
            "waiting_step": {"type": "string", "description": "Số bước đang chờ, từ 01 đến 30. Bỏ trống nếu không lọc."},
            "department": {"type": "string", "description": "Mã hoặc tên công đoạn (Department), ví dụ C04 hoặc Ép. Bỏ trống nếu không lọc."},
            "change_type": {"type": "string", "description": "Mã hoặc tên loại thay đổi, ví dụ 2 hoặc Thiết bị. Bỏ trống nếu không lọc."},
            "waiting": {"type": "boolean", "description": "true: chỉ báo cáo đang xử lý (còn bước chờ, tab Handling trên web); false: chỉ báo cáo đã hoàn thành (không còn bước chờ, tab Done). Bỏ trống nếu không lọc."},
        },
        "required": ["group_by"],
    },
)
def count_reports(
    client: Fivem1eClient,
    group_by: str,
    rank: str = "",
    drbfm: bool | None = None,
    customer_report: bool | None = None,
    waiting_step: str = "",
    department: str = "",
    change_type: str = "",
    waiting: bool | None = None,
) -> dict[str, Any]:
    group = _group_by(group_by)
    if group not in reports._GROUP_BY:
        return _bad_args("group_by phải là một trong: " + ", ".join(reports._GROUP_BY))
    flags: dict[str, bool | None] = {}
    for name, value in (("drbfm", drbfm), ("customer_report", customer_report), ("waiting", waiting)):
        try:
            flags[name] = _flag(value)
        except ValueError:
            return _bad_args(f"{name} phải là true hoặc false")
    drbfm, customer_report, waiting = flags["drbfm"], flags["customer_report"], flags["waiting"]
    step = ""
    if waiting_step not in (None, ""):
        step = reports.step_id(waiting_step)
        if not (step.isdigit() and 1 <= int(step) <= 30):
            return _bad_args("waiting_step phải từ 01 đến 30")
        if waiting is False:
            return _bad_args("waiting=false mâu thuẫn với waiting_step")
    ambiguous = _ambiguous(department, change_type)
    if ambiguous:
        return ambiguous
    filters: dict[str, Any] = {}
    if rank:
        filters["rank"] = str(rank).strip().upper()
    if drbfm is not None:
        filters["drbfm"] = drbfm
    if customer_report is not None:
        filters["customer_report"] = customer_report
    if step:
        filters["waiting_step"] = step
    if department:
        filters["department"] = department
    if change_type:
        filters["change_type"] = change_type
    if waiting is not None:
        filters["waiting"] = waiting
    rows, truncated = _load(client)
    matched = reports.filter_reports(rows, **filters)
    out = reports.count_reports(matched, group)
    result: dict[str, Any] = {
        "group_by": out["group_by"],
        "filters": filters,
        "population": len(rows),
        "total": out["total"],
        "groups": out["groups"],
        "truncated": truncated,
    }
    if waiting or step or group == "waiting_step":
        result["note"] = WAITING_NOTE
    note = _filter_note(department, change_type, out["total"])
    if note:
        result["filter_note"] = note
    return result


@tool(
    name="get_overview",
    description=(
        "Xem tổng quan báo cáo 5M1E: tổng số báo cáo, số đang chờ, hạng A, DRBFM Có và "
        "hai biểu đồ đang chờ theo bộ phận / theo bước. Không nhận tham số; không lọc được "
        "theo tháng hay bộ phận. Dùng cho câu như 'xem tổng quan' hay 'overview'."
    ),
    parameters={"type": "object", "properties": {}, "required": []},
)
def get_overview(client: Fivem1eClient) -> dict[str, Any]:
    rows, truncated = _load(client)
    waiting_rows = reports.filter_reports(rows, waiting=True)
    rank = reports.count_reports(rows, "rank")
    drbfm = reports.count_reports(rows, "drbfm")
    waiting_by_department = reports.count_reports(waiting_rows, "department")
    waiting_by_step = reports.count_reports(waiting_rows, "waiting_step")
    result: dict[str, Any] = {
        "total": len(rows),
        "population": len(rows),
        "truncated": truncated,
        "rank": rank,
        "drbfm": drbfm,
        "waiting_by_department": waiting_by_department,
        "waiting_by_step": waiting_by_step,
        "note": WAITING_NOTE,
    }
    result["_view"] = views.overview_stats(len(rows), {
        "rank": rank,
        "drbfm": drbfm,
        "waiting_step": waiting_by_step,
        "waiting_by_department": waiting_by_department,
    }, truncated)
    return result


@tool(
    name="lookup_department",
    description=(
        "Tra cứu danh mục công đoạn (Department) 5M1E theo mã hoặc tên: các mã B01/C04/... "
        "là công đoạn sản xuất, không phải bộ phận tổ chức. Dùng khi cần biết mã C04 là gì, "
        "hoặc đổi tên công đoạn do người dùng nói sang mã để lọc báo cáo."
    ),
    parameters={
        "type": "object",
        "properties": {
            "keyword": {"type": "string", "description": "Mã hoặc tên công đoạn; để trống để xem danh mục."},
            "limit": {"type": "integer", "description": "Số dòng tối đa (mặc định 50)."},
        },
        "required": [],
    },
)
def lookup_department(keyword: str = "", limit: int = 50) -> dict[str, Any]:
    rows = fields.lookup_departments(keyword)
    shown = rows[: max(1, int(limit or 50))]
    return {"count": len(rows), "departments": shown}


@tool(
    name="lookup_change_type",
    description=(
        "Tra cứu danh mục loại thay đổi 5M1E theo mã hoặc tên. Dùng khi cần biết mã 2 hoặc "
        "0.08995053842966072 là loại gì."
    ),
    parameters={
        "type": "object",
        "properties": {
            "keyword": {"type": "string", "description": "Mã hoặc tên loại thay đổi; để trống để xem danh mục."},
        },
        "required": [],
    },
)
def lookup_change_type(keyword: str = "") -> dict[str, Any]:
    rows = fields.lookup_change_types(keyword)
    return {"count": len(rows), "change_types": rows}


@tool(
    name="get_report_codes",
    description=(
        "Lấy mã bộ phận và mã loại thay đổi của một báo cáo. CHỈ gọi khi người dùng hỏi rõ "
        "về mã, ví dụ 'mã bộ phận là gì', 'mã loại thay đổi là gì'."
    ),
    parameters={
        "type": "object",
        "properties": {
            "report_id": {
                "type": "string",
                "description": "Mã báo cáo hoặc mã quản lý.",
            },
        },
        "required": ["report_id"],
    },
)
def get_report_codes(client: Fivem1eClient, report_id: str) -> dict[str, Any]:
    rows, truncated = _load(client)
    needle = fold(report_id)
    found = [
        row for row in rows
        if needle == fold(row.get("Report_Id")) or needle == fold(row.get("Manage_Code"))
    ]
    if not found:
        return {
            "found": False,
            "report_id": report_id,
            "message": f"Không tìm thấy báo cáo {report_id} trong dữ liệu người dùng được xem.",
            "truncated": truncated,
        }
    found.sort(key=lambda row: fold(row.get("Report_Id")), reverse=True)
    row = found[0]
    department = str(row.get("Department") or "")
    change_type = str(row.get("Change_Type") or "")
    return {
        "found": True,
        "report_id": report_id,
        "department_code": department or None,
        "department_name": fields.department_name(department),
        "change_type_code": change_type or None,
        "change_type_name": fields.change_type_name(change_type),
        "truncated": truncated,
    }


SUMMARY_LIMIT = 5
SUMMARY_LIMIT_NOTE = "Yêu cầu tóm tắt {n} báo cáo; chỉ tóm tắt tối đa 5 báo cáo mới nhất."


@tool(
    name="summarize_report",
    description=(
        "Tóm tắt một báo cáo 5M1E (truyền report_id là mã báo cáo hoặc mã quản lý) hoặc tối đa "
        "5 báo cáo mới nhất theo hạng/bộ phận: nội dung, lý do, bộ phận, hạng, bước đang chờ, "
        "các bước đã xong/bỏ qua/chưa tới và các ngày cấp báo cáo có dữ liệu. "
        "Không có thời điểm từng bước."
    ),
    parameters={
        "type": "object",
        "properties": {
            "report_id": {
                "type": "string",
                "description": "Mã báo cáo (ví dụ PCB_5M1E_20251216_0119) hoặc mã quản lý (ví dụ HB-C04-2512-01). Để trống khi tóm tắt theo hạng/bộ phận.",
            },
            "rank": {"type": "string", "description": "Hạng báo cáo, ví dụ A hoặc B. Để trống nếu không lọc."},
            "department": {"type": "string", "description": "Mã hoặc tên bộ phận, ví dụ C04 hoặc Ép. Để trống nếu không lọc."},
            "limit": {"type": "integer", "description": "Số báo cáo tối đa (tối đa 5; mặc định 5)."},
        },
        "required": [],
    },
)
def summarize_report(
    client: Fivem1eClient,
    report_id: str = "",
    rank: str = "",
    department: str = "",
    limit: int = SUMMARY_LIMIT,
) -> dict[str, Any]:
    rows, truncated = _load(client)
    if report_id and (rank or department):
        return _bad_args("report_id không dùng chung với rank/department")
    if limit in (None, ""):
        limit = SUMMARY_LIMIT
    try:
        requested = int(limit)
    except (TypeError, ValueError):
        return _bad_args("limit phải là số nguyên")
    if report_id:
        needle = fold(report_id)
        found = [
            row for row in rows
            if needle == fold(row.get("Report_Id")) or needle == fold(row.get("Manage_Code"))
        ]
        if not found:
            return {
                "found": False,
                "report_id": report_id,
                "message": f"Không tìm thấy báo cáo {report_id} trong dữ liệu người dùng được xem.",
                "truncated": truncated,
            }
        found.sort(key=lambda row: fold(row.get("Report_Id")), reverse=True)
        result: dict[str, Any] = {
            "found": True,
            "matched": 1,
            "returned": 1,
            "truncated": truncated,
            "reports": [reports.summary_facts(found[0])],
            "note": reports.TIMELINE_NOTE,
        }
        result["_llm"] = dict(result)
        return result
    ambiguous = _ambiguous(department, "")
    if ambiguous:
        return ambiguous
    matched = reports.filter_reports(rows, rank=rank, department=department)
    size = min(max(1, requested), SUMMARY_LIMIT)
    shown = reports.search_reports(matched, "", limit=size)
    result = {
        "found": True,
        "matched": len(matched),
        "returned": len(shown),
        "truncated": truncated,
        "reports": [reports.summary_facts(row) for row in shown],
        "note": reports.TIMELINE_NOTE,
    }
    if requested > SUMMARY_LIMIT or len(matched) > len(shown):
        result["requested"] = requested
        result["limit_note"] = SUMMARY_LIMIT_NOTE.format(n=requested)
    result["_llm"] = dict(result)
    return result


COMPARE_LIMIT = 4
COMPARE_LIMIT_NOTE = "Yêu cầu so sánh {n} báo cáo; chỉ so sánh tối đa 4 báo cáo mới nhất."


@tool(
    name="compare_reports",
    description=(
        "So sánh 2 đến 4 báo cáo 5M1E theo danh sách mã (report_ids cách nhau bởi dấu phẩy) "
        "hoặc theo hạng/bộ phận mới nhất: hạng, bộ phận, bước đang chờ, số bước đã xong/bỏ qua/chưa tới và chênh lệch bước đã xong."
    ),
    parameters={
        "type": "object",
        "properties": {
            "report_ids": {"type": "string", "description": "2-4 mã báo cáo hoặc mã quản lý, cách nhau bằng dấu phẩy."},
            "rank": {"type": "string", "description": "Hạng báo cáo để lấy các báo cáo mới nhất (A/B/C...)."},
            "department": {"type": "string", "description": "Mã hoặc tên bộ phận để lấy các báo cáo mới nhất."},
            "limit": {"type": "integer", "description": "Số báo cáo mới nhất cần so sánh (2-4, mặc định 2)."},
        },
    },
)
def compare_reports(
    client,
    report_id: str = "",
    report_ids: str = "",
    rank: str = "",
    department: str = "",
    limit: int = 2,
) -> dict[str, Any]:
    raw_ids = (report_ids or report_id or "").strip()
    if raw_ids:
        if rank or department:
            return _bad_args("report_ids không dùng chung với rank/department")
        tokens = [t.strip() for t in raw_ids.split(",") if t.strip()]
        if len(tokens) < 2 or len(tokens) > COMPARE_LIMIT:
            return _bad_args("Cần truyền từ 2 đến 4 mã báo cáo để so sánh")
        rows, truncated = _load(client)
        picked: list[dict] = []
        missing: list[str] = []
        for tok in tokens:
            needle = fold(tok)
            matches = [
                r for r in rows
                if needle == fold(r.get("Report_Id")) or needle == fold(r.get("Manage_Code"))
            ]
            if not matches:
                missing.append(tok)
                continue
            matches.sort(key=lambda row: fold(row.get("Report_Id")), reverse=True)
            picked.append(matches[0])
        if missing:
            return {
                "found": False,
                "missing": missing,
                "message": f"Không tìm thấy báo cáo {', '.join(missing)} trong dữ liệu người dùng được xem.",
                "truncated": truncated,
            }
        compared = reports.compare_facts(picked)
        result: dict[str, Any] = {
            "found": True,
            "compared": len(picked),
            "truncated": truncated,
            **compared,
            "note": reports.TIMELINE_NOTE,
        }
        result["_llm"] = dict(result)
        return result

    if limit in (None, ""):
        requested = 2
    elif isinstance(limit, bool):
        return _bad_args("limit phải là số nguyên từ 2 trở lên")
    else:
        try:
            requested = int(limit)
        except (TypeError, ValueError):
            return _bad_args("limit phải là số nguyên từ 2 trở lên")
    if requested < 2:
        return _bad_args("Cần tối thiểu 2 báo cáo để so sánh")

    ambiguous = _ambiguous(department, "")
    if ambiguous:
        return ambiguous
    rows, truncated = _load(client)
    matched = reports.filter_reports(rows, rank=rank, department=department)
    size = min(requested, COMPARE_LIMIT)
    shown = reports.search_reports(matched, "", limit=size)
    if len(shown) < 2:
        return {
            "found": False,
            "matched": len(matched),
            "message": "Không đủ 2 báo cáo phù hợp để so sánh.",
            "truncated": truncated,
        }
    compared = reports.compare_facts(shown)
    result = {
        "found": True,
        "matched": len(matched),
        "compared": len(shown),
        "truncated": truncated,
        **compared,
        "note": reports.TIMELINE_NOTE,
    }
    if requested > COMPARE_LIMIT or len(matched) > len(shown):
        result["requested"] = requested
        result["limit_note"] = COMPARE_LIMIT_NOTE.format(n=requested)
    result["_llm"] = dict(result)
    return result
