"""Status/error display labels for the MMS domain (design rules R3/R4).

Unnamed values are never guessed: an unnamed status shows its code, an
unnamed error shows its ``resolve_basis``.
"""
from __future__ import annotations


def status_label(status_name: str | None, status_code: int | str | None) -> str:
    """Display name for a status, or its code when the system has no name."""
    if isinstance(status_name, str) and status_name.strip():
        return status_name
    if status_code is None or (isinstance(status_code, str) and not status_code.strip()):
        code: int | str = "(trống)"
    else:
        code = status_code
    return f"mã trạng thái {code} (hệ thống chưa có tên chính thức)"


def error_label(row: dict) -> str:
    """Display name for an error row, or its ``resolve_basis`` when unnamed."""
    name = row.get("error_name")
    if name:
        return name
    return f"chưa xác định được tên lỗi (resolve_basis={row.get('resolve_basis') or 'không rõ'})"


# Downtime rows use the field name ``reason`` downstream; same display rule.
reason_label = error_label
