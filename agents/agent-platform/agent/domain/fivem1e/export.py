"""Export caps for 5M1E table views (design D2): CSV-ready cell lists, capped by rows and bytes.

Holds caps only. The browser (Meibook) builds the CSV from ``export_rows``; no file is written here
(unlike MSM ``insight/export.py``, which saves CSV files).
"""
from __future__ import annotations

import json

EXPORT_MAX_ROWS = 2000
EXPORT_MAX_BYTES = 1_000_000
EXPORT_NOTE = "Quá giới hạn xuất (2000 dòng hoặc 1 MB); hãy thu hẹp bộ lọc."

def export_rows(cells: list[list[str]]) -> tuple[list[list[str]] | None, str | None]:
    """``(cells, None)`` when within both caps, else ``(None, EXPORT_NOTE)``.

    Bytes = UTF-8 length of ``json.dumps(cells, ensure_ascii=False)`` (the SSE encoding).
    """
    if len(cells) > EXPORT_MAX_ROWS:
        return None, EXPORT_NOTE
    if len(json.dumps(cells, ensure_ascii=False).encode("utf-8")) > EXPORT_MAX_BYTES:
        return None, EXPORT_NOTE
    return cells, None
