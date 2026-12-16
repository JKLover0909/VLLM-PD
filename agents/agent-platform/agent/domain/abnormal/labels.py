"""Vietnamese labels for Abnormal MES status, step and level values.

Unknown values pass through unchanged (design D2) so a new backend value is
never silently replaced with a guess. Status and step codes are never shown
raw; level values are kept as labels because the user may type them back.
"""
from __future__ import annotations

_STATUS = {
    "1": "Đang xử lý",
    "2": "Đang xử lý (giai đoạn cuối)",
    "3": "Hoàn thành",
}

_STEP = {
    "register": "Khai báo",
    "registration": "Khai báo",
    "containment": "Khoanh vùng",
    "process": "Xử lý hàng",
    "processing": "Xử lý hàng",
    "cause": "Nguyên nhân & Đối sách",
    "countermeasure": "Nguyên nhân & Đối sách",
    "standard": "Tiêu chuẩn",
    "yokoten": "Triển khai ngang (Yokoten)",
    "approve": "Nghiệm thu",
    "approval": "Nghiệm thu",
    "acceptance": "Nghiệm thu",
    "complete": "Hoàn thành",
    "completed": "Hoàn thành",
    "close": "Hoàn thành",
    "closed": "Hoàn thành",
    "pending": "Chờ xử lý",
    "waiting": "Chờ xử lý",
}

_LEVEL = {
    "C1": "C-1",
    "C2": "C-2",
}


def _map(mapping: dict[str, str], value: str) -> str:
    if value is None:
        return ""
    original = str(value)
    return mapping.get(original.strip(), original)


def status_label(value: str) -> str:
    """Vietnamese label for a MES ``Status`` code (1/2/3)."""
    return _map(_STATUS, value)


def step_label(value: str) -> str:
    """Vietnamese label for a MES ``Step_Name`` value."""
    if value is None:
        return ""
    original = str(value)
    return _STEP.get(original.strip().casefold(), original)


def level_label(value: str) -> str:
    """Vietnamese label for an ``Abnormal_Level`` value.

    Product levels (S, S-1, A, B-1, B-2) are already user-facing codes and stay
    unchanged; machine levels C1/C2 are normalised to C-1/C-2.
    """
    return _map(_LEVEL, value)
