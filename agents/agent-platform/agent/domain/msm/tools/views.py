"""Kết quả tool hai mặt: bản cho LLM (`_llm`) và bản hiển thị (`_view`) (002 luồng A).

Bảng do code dựng (không qua LLM): cột cố định theo loại danh sách, tối đa 15 dòng,
CSV đủ mọi dòng qua `insight.export.save_csv`. `tool_message` gửi LLM bản gọn `_llm`
khi có, không bao giờ cắt giữa chuỗi.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from .. import config
from ..insight import export

TOOL_TEXT_LIMIT = 12000
VIEW_ROW_LIMIT = 15
SPILL_TTL_S = 3600


def _spill_dir() -> Path:
    d = config.DATA_DIR / "cache" / "spill"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _sweep_spill(ttl_s: int = SPILL_TTL_S) -> None:
    now = time.time()
    try:
        for p in _spill_dir().glob("spill_*.json"):
            try:
                if now - p.stat().st_mtime > ttl_s:
                    p.unlink(missing_ok=True)
            except OSError:
                pass
    except OSError:
        pass


def save_spill(data: dict) -> str:
    _sweep_spill()
    body = json.dumps(data, ensure_ascii=False, default=str)
    spill_id = "spill_" + hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]
    target = _spill_dir() / f"{spill_id}.json"
    if not target.exists():
        tmp = target.with_suffix(".tmp")
        tmp.write_text(body, encoding="utf-8")
        tmp.replace(target)
    return spill_id

# Cột cố định theo kind (spec US2) — thứ tự khoá đọc trong mỗi dòng `rows`.
COLUMNS: dict[str, list[str]] = {
    "machines": ["Mã máy", "Tên", "Trạng thái", "Hạn hiện tại", "Còn/trễ (ngày)", "PIC", "Bộ phận"],
    "plan": ["Mã máy", "Tên", "Bộ phận", "PIC", "Hạn"],
    "msa": ["Mã máy", "Đối tượng", "Năm", "Kỳ kế tiếp", "Kế hoạch", "Kết quả"],
    "people": ["Mã NV", "Họ tên", "Email", "Bộ phận"],
    "stuck": ["Mã máy", "Tên", "Quy tắc", "Lý do", "Trễ (ngày)", "PIC", "Bước tiếp"],
    "compare": ["Nhóm", "Tổng", "Quá hạn", "Sắp hạn", "Đang làm", "% quá hạn"],
}

# kind → [(nhãn cột, khoá trong dòng)] — hợp đồng khoá với tool trả rows (A2/B1/B2/D2).
_KEYS: dict[str, list[tuple[str, ...]]] = {
    "machines": [("machineId",), ("machineName",), ("displayStatus",), ("currentDueDate",),
                 ("daysLeft",), ("pic",), ("departmentId",)],
    "plan": [("machineId",), ("machineName",), ("departmentName",), ("pic",), ("due",)],
    "msa": [("machineId",), ("object",), ("year",), ("nextEditablePeriod",), ("plan",), ("result",)],
    "people": [("userName",), ("fullName",), ("email",), ("divisionName",)],
    "stuck": [("machineId",), ("machineName",), ("rule",), ("reason",), ("days_late",),
              ("pic",), ("next_step",)],
    "compare": [("group",), ("total",), ("overdue",), ("expiringSoon",), ("inProgress",),
                ("overduePct",)],
}


def _cell(value) -> str:
    """Ô bảng: dict {'kỳ k': ngày} → 'kỳ k: ngày' (kế hoạch/kết quả MSA); None/rỗng → ''."""
    if value in (None, ""):
        return ""
    if isinstance(value, dict):
        return "; ".join(f"{k}: {v}" for k, v in value.items())
    return value


def _cells(kind: str, row: dict) -> list:
    return [_cell(row.get(keys[0])) for keys in _KEYS[kind]]


def table_view(kind: str, rows: list[dict], total: int, title: str) -> dict:
    """Bảng hiển thị: `{"kind":"table","title","columns","rows"(≤15),"total","export_id"}`.

    `rows` là TOÀN BỘ dòng (trước khi cắt ROWS_TO_MODEL): CSV xuất đủ, hiển thị tối đa 15.
    """
    columns = COLUMNS[kind]
    cells = [_cells(kind, r) for r in rows]
    export_id = export.save_csv(columns, cells) if cells else None   # ≥ 1 dòng → luôn có file
    return {"kind": "table", "title": title, "columns": columns,
            "rows": cells[:VIEW_ROW_LIMIT], "total": total, "export_id": export_id}


def llm_digest(kind: str, rows: list[dict], total: int) -> dict:
    """Bản gọn cho LLM: tổng, đếm theo trạng thái/bộ phận (kind `machines`), ≤15 dòng."""
    out: dict = {"total": total}
    if kind == "machines":
        by_status: dict = {}
        by_dept: dict = {}
        for r in rows:
            for key, counter in (("displayStatus", by_status), ("departmentId", by_dept)):
                v = r.get(key)
                if v:
                    counter[v] = counter.get(v, 0) + 1
        out["by_status"] = by_status
        out["by_department"] = by_dept
    columns = COLUMNS[kind]
    out["rows"] = [dict(zip(columns, _cells(kind, r))) for r in rows[:VIEW_ROW_LIMIT]]
    out["truncated"] = len(rows) > VIEW_ROW_LIMIT
    return out


def tool_message(out) -> str:
    """Nội dung tin `role=tool` gửi LLM cho kết quả `out` của một tool.

    Có `_llm` → gửi đúng bản gọn; JSON nhỏ → gửi nguyên vẹn; quá giới hạn → lưu Spill Storage
    và gửi digest tóm tắt cho LLM (không bao giờ cắt giữa chuỗi).
    """
    if isinstance(out, dict) and "_llm" in out:
        return json.dumps(out["_llm"], ensure_ascii=False, default=str)
    s = json.dumps(out, ensure_ascii=False, default=str)
    if len(s) <= TOOL_TEXT_LIMIT:
        return s
    lists = {k: len(v) for k, v in out.items() if isinstance(v, list)} if isinstance(out, dict) else {}
    main_key = max(lists, key=lists.get) if lists else None
    items = out.get(main_key, []) if main_key and isinstance(out, dict) else []
    spill_id = save_spill(out) if isinstance(out, dict) else "spill_unstructured"
    return json.dumps({
        "spill_id": spill_id,
        "count": len(items) if items else max(lists.values(), default=0),
        "sample": items[:VIEW_ROW_LIMIT] if isinstance(items, list) else [],
        "truncated": True,
        "hint": "Dữ liệu đầy đủ đã được lưu vào bộ đệm và hiển thị cho người dùng."
    }, ensure_ascii=False)


def extract_view(out) -> dict | None:
    """Bảng hiển thị do code dựng (`{"kind": "table", ...}`) nếu tool trả; ngược lại None."""
    if isinstance(out, dict):
        return out.get("_view")
    return None
