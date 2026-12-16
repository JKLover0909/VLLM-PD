"""Giải theo lượt: trích form_id từ kết quả tool và xử lý câu hỏi nối tiếp (thứ 2, phiếu đó...)."""
from __future__ import annotations

import re
from typing import Any

from agent_core.resolution import resolve_ordinals

FORM_ID_RE = re.compile(r"Q0202-(?:06|07)-\d{8}-\d{4}")

# Cổng chỉ mục: chỉ chạy resolve_ordinals khi câu có dấu hiệu chỉ mục,
# để không đọc "báo cáo năm nay" (năm = từ số 5) thành "phiếu thứ 5".
_ORDINAL_RE = re.compile(r"thứ|số")
_EDGE_RE = re.compile(r"đầu\s+tiên|cuối\s+cùng")
_DEMONSTRATIVE_RE = re.compile(r"(?:báo cáo|phiếu|cái)\s+(?:đó|này|trên|kia|vừa rồi|vừa xong)")
_NOUNS = ("báo cáo", "phiếu", "cái")


def _add(ids: list[str], seen: set[str], value: Any) -> None:
    fid = str(value or "").strip()
    if fid and FORM_ID_RE.fullmatch(fid) and fid not in seen:
        seen.add(fid)
        ids.append(fid)


def form_ids_from_output(output: Any) -> list[str]:
    """Trích form_id từ output tool: reports / report / similar_cases / form_id (đệ quy qua list)."""
    ids: list[str] = []
    seen: set[str] = set()

    def _scan(obj: Any) -> None:
        if isinstance(obj, dict):
            for key in ("reports", "similar_cases"):
                rows = obj.get(key)
                if isinstance(rows, list):
                    for row in rows:
                        if isinstance(row, dict):
                            _add(ids, seen, row.get("form_id"))
            report = obj.get("report")
            if isinstance(report, dict):
                _add(ids, seen, report.get("form_id"))
            _add(ids, seen, obj.get("form_id"))
        elif isinstance(obj, list):
            for item in obj:
                _scan(item)

    _scan(output)
    return ids


def _with_hints(ids: list[str]) -> tuple[list[str], list[str]]:
    return ids, [f"Người dùng đang nói về phiếu {fid}." for fid in ids]


def resolve_turn(text: str, entities: list[str], form_id_ctx: str | None = None) -> tuple[list[str], list[str]]:
    """Giải câu nói nối tiếp thành (resolved_form_ids, hints) theo thứ tự ưu tiên:
    mã phiếu tường minh -> chỉ mục (thứ 2 / đầu tiên) -> trỏ (phiếu đó) -> ngữ cảnh lượt chat."""
    t = str(text or "")
    known = [str(e).strip() for e in (entities or []) if str(e).strip()]

    explicit = FORM_ID_RE.findall(t)
    if explicit:
        return _with_hints(explicit)

    if _ORDINAL_RE.search(t) or _EDGE_RE.search(t):
        resolved, out_of_range = resolve_ordinals(t, known, nouns=_NOUNS)
        if not out_of_range and resolved:
            return _with_hints(resolved)

    if _DEMONSTRATIVE_RE.search(t) and known:
        return _with_hints([known[-1]])

    if form_id_ctx and str(form_id_ctx).strip():
        return _with_hints([str(form_id_ctx).strip()])

    return [], []
