"""Chuẩn hoá mã máy và gợi ý mã gần đúng (005 clarification)."""
from __future__ import annotations

from agent_core.resolution.clarify import find_near_candidates, normalize_key
from agent_core.resolution.filler import strip_fillers

from .lookup import FUZZY_THRESHOLD

# Từ đệm cuối câu tiếng Việt (005 feedback #5) — chỉ cắt khi đứng riêng ở cuối câu.
_FILLERS = ("được không", "thôi", "nhé", "nha", "đi", "giúp", "hộ", "với", "nhỉ", "nào", "ạ")


def strip_conversational_fillers(text: str | None) -> str:
    """Bỏ các từ đệm cuối câu ('thôi', 'nhé', 'ạ', 'được không'…) để lại nội dung cần tra."""
    return strip_fillers(text or "", _FILLERS)


norm_id = normalize_key


def near_machine_ids(raw: str, all_ids: list[str], limit: int = 3) -> list[str]:
    """Tối đa `limit` mã máy gần với `raw`, theo thứ tự: trùng chuẩn hoá, tiền tố/chứa,
    rồi difflib (ngưỡng FUZZY_THRESHOLD)."""
    return find_near_candidates(raw or "", all_ids, limit=limit, threshold=FUZZY_THRESHOLD)
