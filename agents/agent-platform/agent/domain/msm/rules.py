"""Quy tắc nghiệp vụ MSM được 'cứng hoá' trong code (không để LLM tự suy).

Nguồn: KB 04_HUONG_DAN_SU_DUNG_HDSD.md §2.2.A + đối chiếu số đếm trên UI (03/11/2026:
Overdue 9 / Expiring soon 2 / Start calibration 4 / In progress 5 / No need 7 = 27).
Cột CALIBRATION_STATUS trong DB KHÔNG tự cập nhật theo thời gian → phải tính lại.
"""
from __future__ import annotations

import datetime as dt
import re
import unicodedata
from zoneinfo import ZoneInfo

from agent_core.resolution.temporal import resolve_relative_month

from . import config
from .models import CalibrationRecord, Machine

TZ = ZoneInfo(config.TZ)


def _fold(s) -> str:
    """Bỏ dấu + chữ thường (so khớp chuỗi người dùng nói)."""
    return "".join(c for c in unicodedata.normalize("NFD", str(s or "").casefold().replace("đ", "d"))
                   if unicodedata.category(c) != "Mn").strip()


def normalize_month(s) -> str:
    """Chuỗi tháng người dùng nói → 'YYYY-MM'.

    Nhận `2026-11`, `11/2026`, `11/26`, `T11/26`, `tháng 11`, `11` (năm hiện tại).
    Không hiểu → ValueError câu tiếng Việt (toolbox đổi thành lỗi VALIDATION).
    """
    raw = str(s or "").strip()
    relative = resolve_relative_month(raw, now())
    if relative is not None:
        return relative
    low = " ".join(_fold(raw).split())
    year_now = now().year
    m4 = re.fullmatch(r"(\d{4})-(\d{1,2})", low)             # 2026-11
    mmy = re.fullmatch(r"(\d{1,2})/(\d{4})", low)            # 11/2026
    m2 = re.fullmatch(r"(\d{1,2})/(\d{2})", low)             # 11/26
    tm = re.fullmatch(r"t(\d{1,2})/(\d{2,4})", low)          # T11/26, T11/2026
    mon = re.fullmatch(r"(?:t|thang)?\s*(\d{1,2})", low)     # tháng 11, T11, 11
    if m4:
        year, month = int(m4[1]), int(m4[2])
    elif mmy:
        month, year = int(mmy[1]), int(mmy[2])
    elif m2:
        month, year = int(m2[1]), 2000 + int(m2[2])
    elif tm:
        yy = int(tm[2])
        month, year = int(tm[1]), 2000 + yy if yy < 100 else yy
    elif mon:
        month, year = int(mon[1]), year_now
    else:
        raise ValueError(f"Không hiểu tháng: {raw!r} — dùng YYYY-MM, MM/YYYY, TMM/YY hoặc 'tháng MM'")
    if not 1 <= month <= 12:
        raise ValueError(f"Tháng không hợp lệ: {raw!r} (tháng phải từ 1 đến 12)")
    return f"{year:04d}-{month:02d}"


def now() -> dt.datetime:
    return dt.datetime.now(TZ)


def to_date(unix_sec) -> str | None:
    if unix_sec in (None, "", 0, "0"):
        return None
    return dt.datetime.fromtimestamp(int(float(unix_sec)), TZ).strftime("%Y-%m-%d")


def parse_date(s: str) -> int:
    """'YYYY-MM-DD' (hoặc DD/MM/YYYY) → Unix giây lúc 00:00 giờ VN."""
    s = s.strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"):
        try:
            d = dt.datetime.strptime(s, fmt).replace(tzinfo=TZ)
            return int(d.timestamp())
        except ValueError:
            continue
    raise ValueError(f"Ngày không hợp lệ: {s!r} (dùng YYYY-MM-DD)")


def add_months(unix_sec: int, months: int) -> int:
    d = dt.datetime.fromtimestamp(int(unix_sec), TZ)
    m = d.month - 1 + int(months)
    y, m = d.year + m // 12, m % 12 + 1
    import calendar
    day = min(d.day, calendar.monthrange(y, m)[1])
    return int(d.replace(year=y, month=m, day=day).timestamp())


NOT_DUE = ("Not due yet", "Start calibration", "Expiring soon", "Overdue")


def display_status(m: Machine, today: dt.date | None = None) -> str:
    """Trạng thái hiển thị đúng như web — port từ msm-machine-list.js:_handleStatus (1386-1449).
    Lưu ý: FE KHÔNG dùng isFirstCalibrated (HDSD có nhắc nhưng code không áp dụng)."""
    base = m.get("calibrationStatus")
    if base not in NOT_DUE:
        return base or "?"
    nc = m.get("nextCalibration")
    if not nc:
        return "Overdue"
    today = today or now().date()
    due = dt.datetime.fromtimestamp(int(float(nc)), TZ).date()
    if due < today:
        return "Overdue"
    if (due - today).days <= config.EXPIRING_DAYS:
        return "Expiring soon"
    return "Start calibration"


def days_left(m: dict) -> int | None:
    nc = m.get("nextCalibration")
    if not nc:
        return None
    due = dt.datetime.fromtimestamp(int(float(nc)), TZ).date()
    return (due - now().date()).days


MACHINE_FIELDS = ("machineId", "machineName", "model", "serialNumber", "departmentId", "pic", "status",
                  "calibrationStatus", "isFirstCalibrated", "inspectCycle", "lastCalibration",
                  "nextCalibration", "isMsa", "maker", "spec", "precision", "calibrator",
                  "calibrateSheet", "abnormalSheet", "appliedStandard", "projectName", "purpose", "note")


def machine_view(m: Machine) -> dict:
    """Bản rút gọn cho LLM: ngày đã đổi sang YYYY-MM-DD + trạng thái hiển thị."""
    v = {k: m.get(k) for k in MACHINE_FIELDS if m.get(k) not in (None, "")}
    if "lastCalibration" in v:
        v["lastCalibration"] = to_date(v["lastCalibration"])
    if "nextCalibration" in v:                      # tên rõ nghĩa để LLM không nhầm với nextDueDate
        v["currentDueDate"] = to_date(v.pop("nextCalibration"))
    v["displayStatus"] = display_status(m)
    dl = days_left(m)
    if dl is not None:
        v["daysLeft"] = dl
    return v


def calib_view(r: CalibrationRecord) -> dict:
    out = {}
    for k, v in r.items():
        if v in (None, ""):
            continue
        kk = k if k[0].islower() else "".join(p.capitalize() if i else p.lower()
                                               for i, p in enumerate(k.split("_")))
        if kk in ("calibrationDate", "rescheduleDate", "nextCalibrationHistory", "editDateUnix"):
            v = to_date(v)
        out[kk] = v
    return out
