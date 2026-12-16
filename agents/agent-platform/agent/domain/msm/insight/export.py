"""Xuất CSV cho bảng hiển thị (002 luồng A).

File ghi ở `config.DATA_DIR/"exports"`, UTF-8 có BOM (mở thẳng bằng Excel),
đủ mọi dòng; link tải hết hạn sau 1 giờ (FR-004, spec US2).
"""
from __future__ import annotations

import csv
import re
import time
import uuid

from .. import config

TTL_S = 3600
_ID_RE = re.compile(r"^[0-9a-f]{32}$")               # chỉ nhận id do save_csv sinh ra


def _dir():
    d = config.DATA_DIR / "exports"
    d.mkdir(parents=True, exist_ok=True)
    return d


def path_for(export_id: str):
    """Đường dẫn file CSV theo export_id; None nếu id lạ, file mất hoặc đã quá hạn 1 giờ."""
    if not export_id or not _ID_RE.fullmatch(str(export_id)):
        return None
    p = _dir() / f"{export_id}.csv"
    if not p.exists():
        return None
    if time.time() - p.stat().st_mtime > TTL_S:
        p.unlink(missing_ok=True)                    # hết hạn → dọn luôn
        return None
    return p


def save_csv(columns: list[str], rows: list[list]) -> str:
    """Ghi CSV đủ mọi dòng → export_id."""
    eid = uuid.uuid4().hex
    with (_dir() / f"{eid}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(rows)
    _sweep()
    return eid


def _sweep() -> None:
    """Dọn file quá hạn (gọi nhẹ sau mỗi lần ghi)."""
    now = time.time()
    for p in _dir().glob("*.csv"):
        if now - p.stat().st_mtime > TTL_S:
            p.unlink(missing_ok=True)
