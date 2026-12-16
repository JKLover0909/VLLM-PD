"""Post-answer guards for the MMS Agent: freshness line and unavailable note.

Pure functions; the graph ``guard_node`` (S3 Task 3) calls these.
"""
from __future__ import annotations

import re

from agent_core.config import LLM_MODEL

from .client import Anchor
from .prompts import normalize_language

UNAVAILABLE_PHRASE = "chưa lấy được số liệu"
UNAVAILABLE_PHRASE_JA = "データを取得できませんでした"
UNAVAILABLE_NOTE_JA = "\n\n注意: MMSシステムから一部のデータを取得できませんでした。"
FRESHNESS_MARKERS = ("Số liệu đến", "データ時点")


def freshness_line(anchor: Anchor | None, lang: str = "vi") -> str:
    if anchor is None:
        return ""
    if normalize_language(lang) == "ja":
        return f"データ時点: {anchor.data_max_at:%Y-%m-%d %H:%M}"
    return f"Số liệu đến {anchor.data_max_at:%Y-%m-%d %H:%M}."


def ensure_freshness(text: str, anchor: Anchor | None, lang: str = "vi") -> str:
    if anchor is None or any(marker in text for marker in FRESHNESS_MARKERS):
        return text
    return text.rstrip() + "\n\n" + freshness_line(anchor, lang=lang)


def ensure_unavailable_note(text: str, any_unavailable: bool, lang: str = "vi") -> str:
    if not any_unavailable or is_unavailable_note(text):
        return text
    if normalize_language(lang) == "ja":
        return text + UNAVAILABLE_NOTE_JA
    return text + "\n\nLưu ý: chưa lấy được số liệu từ hệ thống MMS cho một phần câu hỏi trên."


def is_unavailable_note(text: str) -> bool:
    return UNAVAILABLE_PHRASE in (text or "") or UNAVAILABLE_PHRASE_JA in (text or "")


def strip_model_name(text: str, model: str | None = None) -> str:
    effective_model = LLM_MODEL if model is None else model
    if not text or not effective_model:
        return text
    out = re.sub(
        rf"(?i)\b(là|am|is)\s+{re.escape(effective_model)}\s*(?:,|:)?\s+",
        r"\1 ",
        text,
    )
    out, removed = re.subn(
        rf"(?<![\w-]){re.escape(effective_model)}(?![\w-])", "", out
    )
    if removed:
        out = re.sub(r"[ \t]+", " ", out)
        out = re.sub(r" +([,.!?])", r"\1", out)
    return out
