"""Quy tắc nghiệp vụ Abnormal System: chuẩn hóa từ, ngày tháng."""
from __future__ import annotations

import datetime as dt
import re
import unicodedata
from zoneinfo import ZoneInfo

from agent_core.resolution.temporal import resolve_relative_month
from . import config

TZ = ZoneInfo(config.TZ)


def _fold(s) -> str:
    """Bỏ dấu + chữ thường (so khớp chuỗi người dùng nói)."""
    return "".join(
        c for c in unicodedata.normalize("NFD", str(s or "").casefold().replace("đ", "d"))
        if unicodedata.category(c) != "Mn"
    ).strip()


def now() -> dt.datetime:
    return dt.datetime.now(TZ)


def to_date(unix_sec) -> str | None:
    if unix_sec in (None, "", 0, "0"):
        return None
    return dt.datetime.fromtimestamp(int(float(unix_sec)), TZ).strftime("%Y-%m-%d")
