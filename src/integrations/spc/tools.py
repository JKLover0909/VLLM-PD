"""Read-only tools over :class:`SpcClient`.

Upstream rows carry user codes, IP addresses and free-text notes, so every
result is built field by field from an allowlist, and ``_text``/``_number``
drop any value that is not a plain scalar. Limits never come from ``SPC_Data``.
"""
from __future__ import annotations

import math
import re
import struct
import unicodedata
from datetime import datetime
from functools import wraps
from typing import Any
from zoneinfo import ZoneInfo

from .client import SpcClient, SpcError

_TIMEZONE = ZoneInfo("Asia/Ho_Chi_Minh")
_LINE = re.compile(r"[0-9]{6}")
_MONTH = re.compile(r"[0-9]{4}-(0[1-9]|1[0-2])")
_MACHINE_ID = re.compile(r"[A-Za-z0-9_.-]{1,32}")
_SUPPORTED_TYPES = ("R", "S", "MR")

_MAX_LINES = 20
_MAX_ROWS = 30
_MAX_POINTS = 31
_MAX_RESOURCES = 50
_MAX_TEXT = 200

_NO_CAPABILITY = "chưa có giá trị"
_NO_LIMITS = "chưa cấu hình"
_CAPABILITY_NOTE = ("API này không trả chỉ số; web SPC có thể có giá trị, "
                    "hãy kiểm tra trên web.")
_XBAR_LIMITS_NOTE = ("ucl/lcl là giới hạn kiểm soát của biểu đồ Xbar, "
                     "không dùng cho biểu đồ R, S, MR.")
_CHECK_LIST = re.compile(r"[YN]{8}")
_RULE_OFF = "không bật kiểm tra"
_BAD_CHECK_LIST_NOTE = ("Không đọc được cấu hình quy tắc cảnh báo của line "
                        "nên không nêu kết quả quy tắc 1 đến 8.")
_LINKED_ONLY_NOTE = "Chỉ gồm các line có liên kết checksheet."


def _rule_names() -> dict[str, str]:
    """``Data_Master`` warning field -> rule name shown to the model."""
    names = {}
    for prefix, rule in (
        ("Warning_1_1", "1 điểm ngoài giới hạn kiểm soát 3σ"),
        ("Warning_2_9", "9 điểm liên tiếp cùng một phía đường trung tâm"),
        ("Warning_3_6", "6 điểm liên tiếp tăng hoặc giảm"),
        ("Warning_4_14", "14 điểm liên tiếp tăng giảm xen kẽ"),
    ):
        for chart in ("Xbar", "R", "S", "MR"):
            names[f"{prefix}_{chart}"] = f"{rule} ({chart})"
    for key, rule in (
        ("Warning_5_2_3Xbar", "2 trong 3 điểm liên tiếp giữa giới hạn và 2σ"),
        ("Warning_6_4_5_Xbar", "4 trong 5 điểm liên tiếp giữa giới hạn và 1σ"),
        ("Warning_7_15_Point_Xbar", "15 điểm liên tiếp trong vùng 1σ"),
        ("Warning_8_8_Point_Xbar", "8 điểm liên tiếp ngoài vùng 1σ"),
    ):
        names[key] = f"{rule} (Xbar)"
    names["Warning_Excel_0_PointOver_USL_LSL"] = "Điểm vượt USL/LSL"
    return names


_RULES = _rule_names()


def _rule_position(key: str) -> int:
    """Rule number (``Warning_<n>_...``); 1..8 index ``CheckList``, 0 is USL/LSL."""
    return 0 if key.startswith("Warning_Excel_0") else int(key.split("_")[1])


def _rule_checks(master: dict, chart: str) -> tuple[list[dict], bool]:
    """Results of the line's rules, and whether ``CheckList`` was readable."""
    check_list = master.get("CheckList")
    readable = isinstance(check_list, str) and bool(_CHECK_LIST.fullmatch(check_list))
    checks = []
    for key, rule in _RULES.items():
        if not (key.endswith(("Xbar", f"_{chart}")) or key.startswith("Warning_Excel_0")):
            continue
        position = _rule_position(key)
        if position and not readable:
            continue
        off = bool(position) and check_list[position - 1] == "N"
        result = _RULE_OFF if off else _text(master.get(key))
        if result:
            checks.append({"rule": rule, "result": result})
    return checks, readable


class _BadArgs(ValueError):
    pass


def _guard(fn):
    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> dict:
        try:
            return fn(*args, **kwargs)
        except _BadArgs:
            return {"error": "BAD_ARGS"}
        except SpcError:
            return {"error": "UNAVAILABLE"}

    return wrapper


def _string_arg(value: Any) -> str:
    if not isinstance(value, str):
        raise _BadArgs
    return value.strip()


def _line_arg(value: Any) -> str:
    line = _string_arg(value)
    if not _LINE.fullmatch(line):
        raise _BadArgs
    return line


def _current_month() -> str:
    return datetime.now(_TIMEZONE).strftime("%Y-%m")


def _month_arg(value: Any) -> str:
    month = _string_arg(value)
    if not month:
        return _current_month()
    if not _MONTH.fullmatch(month):
        raise _BadArgs
    return month


def _text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    return value.strip()[:_MAX_TEXT] or None


def _single(value: float) -> float:
    return struct.unpack("f", struct.pack("f", value))[0]


def _number(value: Any) -> int | float | None:
    """A finite number, without single-precision noise.

    Some SPC APIs widen a 32-bit float, so 0.1 arrives as 0.10000000149011612.
    Such a value gets back its shortest decimal; any other value is untouched.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None
    if isinstance(value, int) or value.is_integer():
        return value
    try:
        if _single(value) != value:
            return value
    except OverflowError:
        return value
    # Nine significant digits always identify a 32-bit float.
    return next(short for short in (float(f"{value:.{digits}g}") for digits in range(1, 10))
                if _single(short) == value)


def _date(value: Any, source_format: str) -> str | None:
    try:
        return datetime.strptime(value, source_format).date().isoformat()
    except (TypeError, ValueError):
        return None


def _unsupported(line: str) -> dict:
    return {"line": line, "supported": False,
            "message": "Chưa hỗ trợ loại biểu đồ của line này."}


def _master(client: SpcClient, line: str, month: str) -> tuple[dict, dict | None]:
    """``Data_Master`` of ``line``, and the refusal to return if it is unsupported."""
    master = client.main(line, month)["Data_Master"]
    chart = master.get("TypeRSMR")
    if chart in _SUPPORTED_TYPES:
        return master, None
    refusal = _unsupported(line)
    if chart is None or (isinstance(chart, str) and not chart.strip()):
        refusal["message"] = ("Không xác định được loại biểu đồ của line: hãy kiểm tra lại "
                              "mã line, hoặc đây có thể là line biểu đồ P (chưa hỗ trợ).")
    return master, refusal


def _limits(source: dict, extra: tuple[tuple[str, str], ...] = ()) -> dict | str:
    limits = {name: _number(source.get(name.upper())) for name in ("usl", "cl", "lsl")}
    if all(value == 0 for value in limits.values()):
        return _NO_LIMITS
    limits.update({name: _number(source.get(key)) for name, key in extra})
    return limits


def _fold(value: str) -> str:
    """Lower case without accents (``đ`` does not decompose, so map it)."""
    decomposed = unicodedata.normalize("NFD", value.casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c)).replace("đ", "d")


@_guard
def find_line(client: SpcClient, keyword: str) -> dict:
    needle = _fold(_string_arg(keyword))
    if not needle:
        raise _BadArgs
    found: dict[str, dict] = {}
    for row in client.link_checksheets():
        line = _text(row.get("CATEGORY_ID"))
        name = _text(row.get("CATEGORY_NAME"))
        item = _text(row.get("Inspection_Item"))
        if line and any(needle in _fold(value) for value in (line, name, item) if value):
            found.setdefault(line, {"line": line, "name": name, "inspection_item": item})
    result = {"total": len(found), "note": _LINKED_ONLY_NOTE,
              "lines": list(found.values())[:_MAX_LINES]}
    if len(found) > _MAX_LINES:
        result["note"] += f" Chỉ hiển thị {_MAX_LINES}/{len(found)} line."
    if not found:
        result["not_found"] = ("Chỉ tìm trong các line có liên kết checksheet; "
                               "line không liên kết không được tìm.")
    return result


@_guard
def get_line_summary(client: SpcClient, line: str) -> dict:
    # SPC_Main ignores Month (Markdowns/SPC_API.md), so no month is claimed.
    line = _line_arg(line)
    master, refusal = _master(client, line, _current_month())
    if refusal:
        return refusal
    capability = {name: _number(master.get(name.capitalize())) or _NO_CAPABILITY
                  for name in ("cpk", "cp", "cpm", "ppk", "pp")}
    result = {
        "line": line,
        "name": _text(master.get("Category_Name")),
        "inspection_item": _text(master.get("Inspection_Item")),
        "department": _text(master.get("Dep_Name")),
        "chart": master["TypeRSMR"],
        "limits": _limits(master, (("ucl", "UCL_Xbar"), ("lcl", "LCL_Xbar"))),
        "capability": capability,
        "note": "Giới hạn, chỉ số năng lực và kết quả kiểm tra quy tắc không tách theo tháng.",
    }
    if _NO_CAPABILITY in capability.values():
        result["capability_note"] = _CAPABILITY_NOTE
    if isinstance(result["limits"], dict):
        result["limits_note"] = _XBAR_LIMITS_NOTE
    checks, readable = _rule_checks(master, master["TypeRSMR"])
    if not readable:
        result["rule_checks_note"] = _BAD_CHECK_LIST_NOTE
    if checks:
        result["rule_checks"] = checks
    return result


@_guard
def get_measurements(client: SpcClient, line: str, month: str = "", lot: str = "") -> dict:
    line, month, lot = _line_arg(line), _month_arg(month), _string_arg(lot)
    _, refusal = _master(client, line, month)
    if refusal:
        return refusal
    rows = [{
        "date": _date(row.get("Date"), "%d/%m/%Y"),
        "run": _number(row.get("NUMBER_OF_TIMES")),
        "order": _number(row.get("InOrder")),
        "value": _number(row.get("Values")),
        "lot": _text(row.get("Lot_Id")),
        "machine": _text(row.get("Machine_Id")),
        "apn": _text(row.get("APN")),
        "layer": _text(row.get("Layer")),
    } for row in client.data(line, month)]
    if lot:
        rows = [row for row in rows if row["lot"] == lot]
    if not rows:
        searched = f"Line {line}, tháng {month}" + (f", LOT {lot[:_MAX_TEXT]}" if lot else "")
        return {"line": line, "month": month, "total": 0, "rows": [],
                "not_found": f"{searched}: không có số đo."}
    values = [row["value"] for row in rows if row["value"] is not None]
    rows.sort(key=lambda row: (row["date"] or "", row["run"] or 0, row["order"] or 0),
              reverse=True)
    shown = rows[:_MAX_ROWS]
    note = {}
    if len(rows) > _MAX_ROWS:
        text = f"Chỉ hiển thị {_MAX_ROWS}/{len(rows)} dòng mới nhất"
        oldest = min((row["date"] for row in shown if row["date"]), default=None)
        if oldest:
            text += f"; dòng cũ nhất đang hiển thị ngày {oldest}"
        note["note"] = f"{text}."
    return {
        "line": line,
        "month": month,
        **note,
        "total": len(rows),
        "without_value": len(rows) - len(values),
        "min": min(values, default=None),
        "max": max(values, default=None),
        "rows": shown,
    }


@_guard
def get_trend(client: SpcClient, line: str) -> dict:
    line = _line_arg(line)
    master, refusal = _master(client, line, _current_month())
    if refusal:
        return refusal
    chart = client.x_chart(line)
    points = [{
        "date": _date(point.get("Date"), "%Y-%m-%d"),
        "value": _number(point.get("Values")),
        "order": _number(point.get("InOrder")),
        "lot": _text(point.get("Lot_No")),
    } for point in chart["Data"] if isinstance(point, dict)]
    points.sort(key=lambda point: (point["date"] or "", point["order"] or 0))
    points = points[-_MAX_POINTS:]
    dates = [point["date"] for point in points if point["date"]]
    values = [point["value"] for point in points if point["value"] is not None]
    return {
        "line": line,
        "chart": master["TypeRSMR"],
        "limits": _limits(chart),
        **({"from": min(dates), "to": max(dates)} if dates else {}),
        # Stated here because the model miscounts a list this long.
        "point_count": len(points),
        "without_value": len(points) - len(values),
        "min": min(values, default=None),
        "max": max(values, default=None),
        "points": points,
    }


@_guard
def get_line_resources(client: SpcClient, line: str) -> dict:
    line = _line_arg(line)
    machines = {}
    for row in client.machines(line):
        machine_id = _text(row.get("Machine_Id"))
        if machine_id:
            machines[machine_id] = {"machine_id": machine_id,
                                    "name": _text(row.get("Machine_Name"))}
    found = {
        "machines": list(machines.values()),
        "apns": list(dict.fromkeys(filter(None, (_text(r.get("Apn"))
                                                 for r in client.apns(line))))),
        "lots": list(dict.fromkeys(filter(None, (_text(r.get("Lot_Id"))
                                                 for r in client.lots(line))))),
    }
    result = {"line": line}
    result.update({key: items[:_MAX_RESOURCES] for key, items in found.items()})
    cut = [f"{key}: {len(items)}" for key, items in found.items()
           if len(items) > _MAX_RESOURCES]
    if cut:
        result["note"] = (f"Danh sách bị cắt còn {_MAX_RESOURCES} mục, "
                          "không nhất thiết là mục mới nhất. "
                          f"Tổng số: {', '.join(cut)}.")
    return result


@_guard
def check_lock(client: SpcClient, machine_id: str) -> dict:
    machine_id = _string_arg(machine_id)
    if not _MACHINE_ID.fullmatch(machine_id):
        raise _BadArgs
    # Only "0" (known machine) and "" (unknown machine) were ever observed; any
    # other value must not be read as locked or unlocked (Markdowns/SPC_API.md).
    status = client.machine_lock(machine_id)
    if not (isinstance(status, list) and len(status) == 1 and isinstance(status[0], str)):
        return {"error": "UNAVAILABLE"}
    if status[0] == "":
        return {"machine_id": machine_id, "total": 0,
                "message": "Không tìm thấy máy trên SPC.",
                "not_found": f"Không tìm thấy máy {machine_id} trên SPC. "
                             "Không được hiểu là máy không bị khoá."}
    message = ("SPC không ghi nhận khoá cho máy này." if status[0] == "0" else
               "Chưa xác định được trạng thái khoá của máy. Hãy kiểm tra trên web SPC.")
    return {"machine_id": machine_id, "message": message}


def _tool(fn, description: str, required: tuple[str, ...], **properties: str) -> dict:
    return {
        "name": fn.__name__,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": {name: {"type": "string", "description": text}
                           for name, text in properties.items()},
            "required": list(required),
        },
        "fn": fn,
    }


_LINE_HELP = "Mã line gồm 6 chữ số."
_MONTH_HELP = "Tháng dạng YYYY-MM; không truyền là tháng hiện tại (giờ Việt Nam)."

TOOLS: dict[str, dict[str, Any]] = {entry["name"]: entry for entry in (
    _tool(find_line,
          "Tìm mã line SPC theo tên, hạng mục kiểm tra hoặc một phần mã. "
          "Chỉ gồm line có liên kết checksheet.",
          ("keyword",), keyword="Từ khoá cần tìm."),
    _tool(get_line_summary,
          "Thông tin line SPC: hạng mục, loại biểu đồ, giới hạn, chỉ số năng lực, "
          "quy tắc cảnh báo. Các số này không tách theo tháng.",
          ("line",), line=_LINE_HELP),
    _tool(get_measurements,
          "Số đo đã nhập của line trong một tháng: tổng số dòng, min/max, các dòng "
          "mới nhất. Không trả giới hạn.",
          ("line",), line=_LINE_HELP, month=_MONTH_HELP,
          lot="Mã LOT cần lọc (khớp chính xác); không truyền là mọi LOT."),
    _tool(get_trend,
          "Các điểm gần đây trên biểu đồ xu hướng của line, kèm USL/CL/LSL.",
          ("line",), line=_LINE_HELP),
    _tool(get_line_resources,
          "Danh sách máy, APN và LOT của line.",
          ("line",), line=_LINE_HELP),
    _tool(check_lock,
          "Kiểm tra SPC có ghi nhận khoá máy hay không, theo mã máy.",
          ("machine_id",), machine_id="Mã máy, ví dụ lấy từ danh sách máy của line."),
)}
