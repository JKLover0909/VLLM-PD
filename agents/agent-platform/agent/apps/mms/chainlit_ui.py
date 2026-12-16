"""UI helpers for the MMS Chainlit page (no Chainlit runtime dependency).

Mirrors abnormal's ``starters()``: (label, message) pairs for cl.Starter.
"""
from __future__ import annotations

# The five binding sample questions (design 2026-12-10, §1).
_QUESTIONS: list[tuple[str, str]] = [
    ("Dừng máy hôm qua", "Máy E201-01 hôm qua dừng vì lỗi gì, bao nhiêu phút?"),
    ("Completion thấp nhất tháng trước", "Máy nào có completion_ok_pct thấp nhất tháng trước?"),
    ("Nhiệt độ vượt spec 7 ngày", "Nhiệt độ buồng sấy vượt spec bao nhiêu lần trong 7 ngày?"),
    ("Task quá hạn", "Bao nhiêu task đang quá hạn, thuộc nhóm máy nào?"),
    ("Vật tư tiêu thụ nhiều nhất", "Vật tư nào tiêu thụ nhiều nhất cho sửa chữa tháng này?"),
]


def starters() -> list[tuple[str, str]]:
    """Danh sách các câu hỏi gợi ý ban đầu cho người dùng."""
    return list(_QUESTIONS)
