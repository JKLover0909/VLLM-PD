"""Read-only MMS tools: machines, current state, downtime, output/OEE,
availability, monitor, PM tasks/completion, work orders and material
usage (S2 Tasks 1-3).

Uniform result: ``{"found", "total", "rows", "note", "data_as_of"}``; the
error path adds ``"unavailable": True``. Counts always come from the
envelope ``total``; rows are compacted to the first 100 with an explicit
note. Importing this module registers the tools in ``TOOLS``.
"""
from __future__ import annotations

import math
import re
from typing import Any

from ..client import MmsBadParams, MmsViewUnavailable
from ..labels import error_label, status_label
from ..temporal import parse_day
from .registry import tool

MAX_ROWS = 100
UNAVAILABLE_NOTE = "chưa lấy được số liệu (dịch vụ dữ liệu tạm không trả lời được)"
BAD_DATE_NOTE = "ngày không hợp lệ (định dạng YYYY-MM-DD)"
BAD_MONTH_NOTE = "tháng không hợp lệ (định dạng YYYY-MM)"
MATERIAL_GRAIN_NOTE = "qty tính theo task bảo trì, nhóm riêng theo đơn vị"
_MONTH_RE = re.compile(r"^\d{4}-\d{2}$")


def _data_as_of(client) -> str | None:
    """Anchor ``data_max_at`` as ISO seconds; never raises."""
    anchor = None
    try:
        anchor = client.get_anchor()
    except Exception:  # noqa: BLE001 - fall back to the retained anchor below
        anchor = None
    if anchor is None:
        anchor = getattr(client, "last_anchor", None)
    if anchor is None:
        return None
    data_max_at = (
        anchor.get("data_max_at") if isinstance(anchor, dict) else getattr(anchor, "data_max_at", None)
    )
    if data_max_at is None:
        return None
    return data_max_at.isoformat(timespec="seconds") if hasattr(data_max_at, "isoformat") else str(data_max_at)


def _unavailable(client) -> dict[str, Any]:
    return {
        "found": False,
        "total": 0,
        "rows": [],
        "note": UNAVAILABLE_NOTE,
        "unavailable": True,
        "data_as_of": _data_as_of(client),
    }


def _compact(client, envelope: dict, rows: list[dict]) -> dict[str, Any]:
    try:
        total = int(envelope.get("total"))
    except (TypeError, ValueError):
        total = len(rows)
    shown = list(rows[:MAX_ROWS])
    note = f"còn {total - len(shown)} bản ghi chưa hiển thị" if total > len(shown) else None
    return {
        "found": total > 0,
        "total": total,
        "rows": shown,
        "note": note,
        "data_as_of": _data_as_of(client),
    }


def _wire_bool(value: Any) -> str:
    if isinstance(value, str):
        return "true" if value.strip().lower() in {"true", "1", "yes"} else "false"
    return "true" if value else "false"


def _present(params: dict[str, Any], key: str, value: Any) -> None:
    if value is not None and value != "":
        params[key] = value


def _no_result(client, note: str) -> dict[str, Any]:
    """Clean not-found/bad-input result: no ``unavailable`` key."""
    return {
        "found": False,
        "total": 0,
        "rows": [],
        "note": note,
        "data_as_of": _data_as_of(client),
    }


def _date_error(client, *dates: Any) -> dict[str, Any] | None:
    """Bad-date result if any given date fails ``parse_day``, else None."""
    try:
        for value in dates:
            parse_day(value)
    except ValueError:
        return _no_result(client, BAD_DATE_NOTE)
    return None


def _month_error(client, month: Any) -> dict[str, Any] | None:
    """Bad-month result unless ``month`` is YYYY-MM with month 01-12."""
    if not isinstance(month, str) or not _MONTH_RE.fullmatch(month):
        return _no_result(client, BAD_MONTH_NOTE)
    if not 1 <= int(month[5:7]) <= 12:
        return _no_result(client, BAD_MONTH_NOTE)
    return None


def _status_rows(raw_rows: Any) -> list[dict]:
    """Copied rows with an added ``status_label``; original keys kept (R4)."""
    rows: list[dict] = []
    for raw in raw_rows or []:
        row = dict(raw)
        row["status_label"] = status_label(row.get("status_name"), row.get("status_code"))
        rows.append(row)
    return rows


@tool(
    name="search_machines",
    description=(
        "Tìm máy theo mã/loại máy trong danh mục máy MMS. Dùng cho câu hỏi máy nào tồn tại, "
        "máy thuộc loại máy nào, máy có đang hoạt động không."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Từ khóa tìm theo mã máy hoặc loại máy (tùy chọn)."},
            "machine_type_id": {"type": "string", "description": "Mã loại máy (tùy chọn)."},
            "active_only": {
                "type": "boolean",
                "description": "Chỉ lấy máy đang hoạt động (mặc định true).",
            },
        },
        "required": [],
    },
)
def search_machines(client, query=None, machine_type_id=None, active_only=True):
    params: dict[str, Any] = {"active_only": _wire_bool(active_only), "page_size": MAX_ROWS}
    _present(params, "query", query)
    _present(params, "machine_type_id", machine_type_id)
    try:
        envelope = client.get("machines", **params)
    except (MmsViewUnavailable, MmsBadParams):
        return _unavailable(client)
    return _compact(client, envelope, list(envelope.get("items") or []))


@tool(
    name="get_machine_current_state",
    description=(
        "Trạng thái hiện tại của một máy MMS theo mã máy (mã trạng thái, tên trạng thái, "
        "thời điểm bắt đầu và số giây đã ở trạng thái). Dùng cho câu hỏi máy đang chạy hay "
        "dừng, từ khi nào."
    ),
    parameters={
        "type": "object",
        "properties": {
            "machine_id": {"type": "string", "description": "Mã máy, ví dụ E201-01."},
        },
        "required": ["machine_id"],
    },
)
def get_machine_current_state(client, machine_id):
    params: dict[str, Any] = {"page_size": MAX_ROWS}
    _present(params, "machine_id", machine_id)
    try:
        envelope = client.get("machine-current-state", **params)
    except (MmsViewUnavailable, MmsBadParams):
        return _unavailable(client)
    return _compact(client, envelope, list(envelope.get("items") or []))


@tool(
    name="get_downtime",
    description=(
        "Thời gian dừng máy theo ngày và lý do dừng của một máy MMS trong khoảng ngày. "
        "Mỗi bản ghi có số phút dừng và lý do; lỗi chưa có tên hiển thị theo resolve_basis."
    ),
    parameters={
        "type": "object",
        "properties": {
            "machine_id": {"type": "string", "description": "Mã máy, ví dụ E201-01."},
            "from_date": {"type": "string", "description": "Ngày bắt đầu, định dạng YYYY-MM-DD."},
            "to_date": {"type": "string", "description": "Ngày kết thúc, định dạng YYYY-MM-DD."},
        },
        "required": ["machine_id", "from_date", "to_date"],
    },
)
def get_downtime(client, machine_id, from_date, to_date):
    try:
        parse_day(from_date)
        parse_day(to_date)
    except ValueError:
        return {
            "found": False,
            "total": 0,
            "rows": [],
            "note": BAD_DATE_NOTE,
            "data_as_of": _data_as_of(client),
        }
    params: dict[str, Any] = {
        "from_date": from_date,
        "to_date": to_date,
        "page_size": MAX_ROWS,
    }
    _present(params, "machine_id", machine_id)
    try:
        envelope = client.get("downtime-reason-daily", **params)
    except (MmsViewUnavailable, MmsBadParams):
        return _unavailable(client)
    rows: list[dict] = []
    for raw in envelope.get("items") or []:
        row = dict(raw)
        reason = row.get("reason")
        if not (isinstance(reason, str) and reason.strip()):
            row["reason"] = error_label(row)
        rows.append(row)
    return _compact(client, envelope, rows)


@tool(
    name="get_output_and_oee",
    description=(
        "Sản lượng và OEE theo ngày của máy MMS trong khoảng ngày (availability, "
        "quality và qty cạnh quality_pct). quality_pct có thể trống khi qty bằng 0; "
        "khi đó để trống, không suy thành 0."
    ),
    parameters={
        "type": "object",
        "properties": {
            "from_date": {"type": "string", "description": "Ngày bắt đầu, định dạng YYYY-MM-DD."},
            "to_date": {"type": "string", "description": "Ngày kết thúc, định dạng YYYY-MM-DD."},
            "machine_id": {"type": "string", "description": "Mã máy, ví dụ E201-01 (tùy chọn)."},
        },
        "required": ["from_date", "to_date"],
    },
)
def get_output_and_oee(client, from_date, to_date, machine_id=None):
    error = _date_error(client, from_date, to_date)
    if error is not None:
        return error
    params: dict[str, Any] = {
        "from_date": from_date,
        "to_date": to_date,
        "page_size": MAX_ROWS,
    }
    _present(params, "machine_id", machine_id)
    try:
        envelope = client.get("oee-daily", **params)
    except (MmsViewUnavailable, MmsBadParams):
        return _unavailable(client)
    rows: list[dict] = []
    for raw in envelope.get("items") or []:
        row = dict(raw)
        # R3: performance_pct is always NULL upstream; never report it.
        row.pop("performance_pct", None)
        if "qty" not in row:
            row["qty"] = row.get("output_qty")
        rows.append(row)
    return _compact(client, envelope, rows)


@tool(
    name="get_availability",
    description=(
        "Availability theo ngày của máy MMS trong khoảng ngày, kèm coverage_pct "
        "(tỷ lệ thời gian quan sát được bao phủ)."
    ),
    parameters={
        "type": "object",
        "properties": {
            "from_date": {"type": "string", "description": "Ngày bắt đầu, định dạng YYYY-MM-DD."},
            "to_date": {"type": "string", "description": "Ngày kết thúc, định dạng YYYY-MM-DD."},
            "machine_id": {"type": "string", "description": "Mã máy, ví dụ E201-01 (tùy chọn)."},
        },
        "required": ["from_date", "to_date"],
    },
)
def get_availability(client, from_date, to_date, machine_id=None):
    error = _date_error(client, from_date, to_date)
    if error is not None:
        return error
    params: dict[str, Any] = {
        "from_date": from_date,
        "to_date": to_date,
        "page_size": MAX_ROWS,
    }
    _present(params, "machine_id", machine_id)
    try:
        envelope = client.get("availability-daily", **params)
    except (MmsViewUnavailable, MmsBadParams):
        return _unavailable(client)
    return _compact(client, envelope, list(envelope.get("items") or []))


@tool(
    name="get_monitor",
    description=(
        "Điểm đo giám sát MMS: giá trị mới nhất (monitor-latest) hoặc số lần ngoài "
        "spec trong khoảng ngày (out_of_spec_only=true). Tìm điểm đo bằng nhãn tiếng "
        "Việt (label, khớp một phần, không phân biệt hoa thường), theo máy "
        "(machine_id), hoặc không có điều kiện thì liệt kê danh mục điểm đo."
    ),
    parameters={
        "type": "object",
        "properties": {
            "from_date": {"type": "string", "description": "Ngày bắt đầu, định dạng YYYY-MM-DD (tùy chọn)."},
            "to_date": {"type": "string", "description": "Ngày kết thúc, định dạng YYYY-MM-DD (tùy chọn)."},
            "machine_id": {"type": "string", "description": "Mã máy, ví dụ E201-01 (tùy chọn)."},
            "label": {"type": "string", "description": "Nhãn điểm đo tiếng Việt hoặc một phần của nhãn (tùy chọn)."},
            "out_of_spec_only": {
                "type": "boolean",
                "description": "Chỉ lấy điểm đo ngoài spec trong khoảng ngày (mặc định false).",
            },
        },
        "required": [],
    },
)
def get_monitor(
    client, from_date=None, to_date=None, machine_id=None, label=None, out_of_spec_only=False
):
    error = _date_error(
        client, *(d for d in (from_date, to_date) if d is not None)
    )
    if error is not None:
        return error
    clean_label = label.strip() if isinstance(label, str) and label.strip() else None
    out_of_spec = _wire_bool(out_of_spec_only) == "true"

    command_code = None
    if clean_label is not None:
        # Server-side `label` filter (case-insensitive substring on
        # label_vi): an unfiltered monitor-points fetch times out on the
        # live server. The casefold check below stays as a second filter.
        try:
            envelope = client.get(
                "monitor-points", label=clean_label, page_size=MAX_ROWS
            )
            point_rows = list(envelope.get("items") or [])
        except MmsViewUnavailable:
            return _unavailable(client)
        except MmsBadParams as exc:
            return _no_result(client, str(exc))
        needle = clean_label.casefold()
        matches = [
            row
            for row in point_rows or []
            if isinstance(row.get("label_vi"), str) and needle in row["label_vi"].casefold()
        ]
        if not matches:
            return _no_result(
                client, f"không tìm thấy điểm đo khớp nhãn '{clean_label}'"
            )
        if len(matches) > 1:
            candidates = ", ".join(str(row.get("label_vi")) for row in matches)
            return _no_result(
                client,
                f"nhãn '{clean_label}' khớp nhiều điểm đo: {candidates}",
            )
        command_code = matches[0].get("command_code")

    if clean_label is None and not machine_id and not out_of_spec:
        # No target at all: catalogue of monitor points.
        try:
            envelope = client.get("monitor-points", page_size=MAX_ROWS)
        except MmsViewUnavailable:
            return _unavailable(client)
        except MmsBadParams as exc:
            return _no_result(client, str(exc))
        return _compact(client, envelope, list(envelope.get("items") or []))

    if out_of_spec:
        params: dict[str, Any] = {"page_size": MAX_ROWS}
        _present(params, "machine_id", machine_id)
        _present(params, "command_code", command_code)
        _present(params, "from_date", from_date)
        _present(params, "to_date", to_date)
        try:
            envelope = client.get("monitor-out-of-spec", **params)
        except MmsViewUnavailable:
            return _unavailable(client)
        except MmsBadParams as exc:
            return _no_result(client, str(exc))
        return _compact(client, envelope, list(envelope.get("items") or []))

    params = {"page_size": MAX_ROWS}
    _present(params, "machine_id", machine_id)
    _present(params, "command_code", command_code)
    try:
        envelope = client.get("monitor-latest", **params)
    except MmsViewUnavailable:
        return _unavailable(client)
    except MmsBadParams:
        # Guard: neither machine_id nor a resolved command_code.
        return _no_result(client, "cần machine_id hoặc label/command_code")
    return _compact(client, envelope, list(envelope.get("items") or []))


@tool(
    name="get_pm_tasks",
    description=(
        "Task bảo trì (PM) của máy MMS, lọc theo mã máy, mã trạng thái, chỉ lấy "
        "task quá hạn (overdue_only) hoặc khoảng ngày kế hoạch. Mỗi bản ghi có "
        "status_label kèm status_code/status_name gốc."
    ),
    parameters={
        "type": "object",
        "properties": {
            "machine_id": {"type": "string", "description": "Mã máy, ví dụ E201-01 (tùy chọn)."},
            "status_code": {"type": "string", "description": "Mã trạng thái task (tùy chọn)."},
            "overdue_only": {
                "type": "boolean",
                "description": "Chỉ lấy task bảo trì quá hạn (mặc định false).",
            },
            "from_date": {"type": "string", "description": "Ngày kế hoạch bắt đầu, định dạng YYYY-MM-DD (tùy chọn)."},
            "to_date": {"type": "string", "description": "Ngày kế hoạch kết thúc, định dạng YYYY-MM-DD (tùy chọn)."},
        },
        "required": [],
    },
)
def get_pm_tasks(
    client, machine_id=None, status_code=None, overdue_only=False, from_date=None, to_date=None
):
    error = _date_error(client, *(d for d in (from_date, to_date) if d is not None))
    if error is not None:
        return error
    params: dict[str, Any] = {"page_size": MAX_ROWS}
    _present(params, "machine_id", machine_id)
    _present(params, "status_code", status_code)
    _present(params, "from_date", from_date)
    _present(params, "to_date", to_date)
    if _wire_bool(overdue_only) == "true":
        params["overdue_only"] = "true"
    try:
        envelope = client.get("pm-tasks", **params)
    except (MmsViewUnavailable, MmsBadParams):
        return _unavailable(client)
    return _compact(client, envelope, _status_rows(envelope.get("items")))


def _overdue_task_count(value: Any) -> int:
    if value is None or isinstance(value, bool):
        return 0
    try:
        return int(float(value))
    except (TypeError, ValueError, OverflowError):
        return 0


@tool(
    name="get_pm_overdue",
    description=(
        "Số task bảo trì quá hạn chưa hoàn thành, tổng hợp theo máy và tuần "
        "(mỗi bản ghi: machine_id, week_start_date, overdue_task_count). "
        "Dùng tool này để đếm task quá hạn theo máy/nhóm máy; không liệt kê "
        "get_pm_tasks theo từng máy để đếm. "
        "Kết quả đã cộng dồn theo máy, `total` là tổng số task quá hạn; "
        "trả lời theo machine_id, không tra loại máy của từng máy. "
        "Mỗi dòng đã kèm machine_type_name (có thể null nếu máy "
        "chưa có loại) để trả lời theo nhóm máy mà không cần gọi search_machines."
        " Chỉ cần gọi tool này một lần cho câu hỏi đếm task quá hạn."
    ),
    parameters={
        "type": "object",
        "properties": {
            "machine_id": {"type": "string", "description": "Mã máy, ví dụ E201-01 (tùy chọn)."},
            "from_date": {"type": "string", "description": "Ngày bắt đầu, định dạng YYYY-MM-DD (tùy chọn)."},
            "to_date": {"type": "string", "description": "Ngày kết thúc, định dạng YYYY-MM-DD (tùy chọn)."},
        },
        "required": [],
    },
)
def get_pm_overdue(client, machine_id=None, from_date=None, to_date=None):
    error = _date_error(client, *(d for d in (from_date, to_date) if d is not None))
    if error is not None:
        return error
    params: dict[str, Any] = {"page_size": 500}
    _present(params, "machine_id", machine_id)
    _present(params, "from_date", from_date)
    _present(params, "to_date", to_date)
    try:
        raw_rows = client.fetch_all("pm-overdue", **params)
    except (MmsViewUnavailable, MmsBadParams):
        return _unavailable(client)
    raw_rows = raw_rows or []
    aggregated: dict[Any, dict[str, Any]] = {}
    for raw in raw_rows:
        machine_id_value = raw.get("machine_id")
        entry = aggregated.setdefault(
            machine_id_value,
            {"machine_id": machine_id_value, "overdue_task_count": 0, "week_count": 0},
        )
        entry["overdue_task_count"] += _overdue_task_count(raw.get("overdue_task_count"))
        entry["week_count"] += 1
    try:
        type_rows = client.fetch_all("machines", page_size=500)
    except (MmsViewUnavailable, MmsBadParams):
        type_rows = []
    machine_types: dict[Any, Any] = {}
    for type_row in type_rows or []:
        if not isinstance(type_row, dict):
            continue
        type_machine_id = type_row.get("machine_id")
        if type_machine_id is None:
            continue
        machine_types[type_machine_id] = type_row.get("machine_type_name")
    for entry in aggregated.values():
        entry["machine_type_name"] = machine_types.get(entry["machine_id"])
    grand_total = sum(entry["overdue_task_count"] for entry in aggregated.values())
    rows = sorted(
        aggregated.values(),
        key=lambda entry: (-entry["overdue_task_count"], str(entry["machine_id"])),
    )[:MAX_ROWS]
    note = (
        f"Đã cộng dồn {len(raw_rows)} bản ghi máy×tuần; "
        f"total là tổng số task quá hạn. Hiển thị tối đa {MAX_ROWS} máy nhiều task quá hạn nhất."
        if rows
        else None
    )
    return {
        "found": grand_total > 0,
        "total": grand_total,
        "rows": rows,
        "note": note,
        "data_as_of": _data_as_of(client),
    }


def _completion_sort_key(row: dict) -> tuple[int, float]:
    """Ascending ``completion_ok_pct``; missing/unreadable values sort last."""
    raw = row.get("completion_ok_pct")
    if raw is None or isinstance(raw, bool):
        return (1, 0.0)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return (1, 0.0)
    return (0, value) if math.isfinite(value) else (1, 0.0)


@tool(
    name="get_pm_completion",
    description=(
        "Tỉ lệ completion_ok_pct theo tháng của máy MMS, kèm basis STATUS và "
        "các số đếm theo trạng thái. Bản ghi sắp xếp tăng dần theo "
        "completion_ok_pct, giá trị trống xếp cuối."
    ),
    parameters={
        "type": "object",
        "properties": {
            "month": {"type": "string", "description": "Tháng, định dạng YYYY-MM, ví dụ 2026-11."},
        },
        "required": ["month"],
    },
)
def get_pm_completion(client, month):
    error = _month_error(client, month)
    if error is not None:
        return error
    try:
        envelope = client.get("pm-completion-monthly", month=month, page_size=MAX_ROWS)
    except (MmsViewUnavailable, MmsBadParams):
        return _unavailable(client)
    rows = sorted((dict(raw) for raw in envelope.get("items") or []), key=_completion_sort_key)
    return _compact(client, envelope, rows)


@tool(
    name="get_work_orders",
    description=(
        "Work order của máy MMS, lọc theo mã máy, mã trạng thái hoặc chỉ lấy "
        "work order quá hạn. Mỗi bản ghi có status_label kèm status_code/"
        "status_name gốc; work order có is_daily_report kèm daily_report khớp "
        "theo wo_code nếu lấy được."
    ),
    parameters={
        "type": "object",
        "properties": {
            "machine_id": {"type": "string", "description": "Mã máy, ví dụ E201-01 (tùy chọn)."},
            "status_code": {"type": "string", "description": "Mã trạng thái work order (tùy chọn)."},
            "overdue_only": {
                "type": "boolean",
                "description": "Chỉ lấy work order quá hạn (mặc định false).",
            },
        },
        "required": [],
    },
)
def get_work_orders(client, machine_id=None, status_code=None, overdue_only=False):
    params: dict[str, Any] = {"page_size": MAX_ROWS}
    _present(params, "machine_id", machine_id)
    _present(params, "status_code", status_code)
    if _wire_bool(overdue_only) == "true":
        params["overdue_only"] = "true"
    try:
        envelope = client.get("work-orders", **params)
    except (MmsViewUnavailable, MmsBadParams):
        return _unavailable(client)
    rows = _status_rows(envelope.get("items"))
    daily_unchecked = False
    for row in rows:
        if not row.get("is_daily_report"):
            continue
        # Per-code fetch (wo_code is allow-listed): a bulk page-1 fetch can
        # miss a daily report for this work order. Best-effort only: a
        # failure/miss attaches None and is flagged in the note below.
        code = row.get("wo_code")
        report: dict | None = None
        if code is not None:
            try:
                daily_envelope = client.get("wo-daily-reports", wo_code=code, page_size=MAX_ROWS)
            except (MmsViewUnavailable, MmsBadParams):
                daily_envelope = None
            if daily_envelope is not None:
                for raw in daily_envelope.get("items") or []:
                    if raw.get("wo_code") == code:
                        report = dict(raw)
                        break
        row["daily_report"] = report
        if report is None:
            daily_unchecked = True
    result = _compact(client, envelope, rows)
    if daily_unchecked:
        suffix = "chưa kiểm tra được daily report cho một số work order"
        result["note"] = f"{result['note']}; {suffix}" if result["note"] else suffix
    return result


@tool(
    name="get_material_usage",
    description=(
        "Số lượng vật tư theo task bảo trì trong tháng của máy MMS, nhóm theo "
        "vật tư và đơn vị (không cộng số lượng của các đơn vị khác nhau), "
        "sắp xếp giảm dần theo qty."
    ),
    parameters={
        "type": "object",
        "properties": {
            "month": {"type": "string", "description": "Tháng, định dạng YYYY-MM, ví dụ 2026-12."},
            "machine_id": {"type": "string", "description": "Mã máy, ví dụ E201-01 (tùy chọn)."},
        },
        "required": ["month"],
    },
)
def get_material_usage(client, month, machine_id=None):
    error = _month_error(client, month)
    if error is not None:
        return error
    params: dict[str, Any] = {"month": month}
    _present(params, "machine_id", machine_id)
    try:
        raw_rows = client.fetch_all("material-usage", **params)
    except (MmsViewUnavailable, MmsBadParams):
        return _unavailable(client)
    groups: dict[tuple[Any, Any, Any], dict[str, Any]] = {}
    skipped = 0
    for raw in raw_rows or []:
        qty_raw = raw.get("qty")
        if qty_raw is None or isinstance(qty_raw, bool):
            skipped += 1
            continue
        try:
            qty = float(qty_raw)
        except (TypeError, ValueError):
            skipped += 1
            continue
        if not math.isfinite(qty):
            skipped += 1
            continue
        key = (raw.get("material_id"), raw.get("material_name"), raw.get("unit"))
        if key not in groups:
            groups[key] = {
                "material_id": key[0],
                "material_name": key[1],
                "unit": key[2],
                "qty": 0.0,
            }
        groups[key]["qty"] += qty
    sorted_groups = sorted(groups.values(), key=lambda group: group["qty"], reverse=True)
    total = len(sorted_groups)
    shown = sorted_groups[:MAX_ROWS]
    notes = [MATERIAL_GRAIN_NOTE]
    if skipped:
        notes.append(f"bỏ qua {skipped} bản ghi qty không đọc được")
    if total > len(shown):
        notes.append(f"còn {total - len(shown)} bản ghi chưa hiển thị")
    return {
        "found": total > 0,
        "total": total,
        "rows": shown,
        "note": "; ".join(notes),
        "data_as_of": _data_as_of(client),
    }
