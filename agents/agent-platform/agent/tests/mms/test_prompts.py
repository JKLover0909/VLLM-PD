"""MMS prompts (S3 Task 1): anti-fabrication rules and anchor context.

No network, no LLM, no session date: the prompt context derives only from
a fixed Anchor.
"""
import sys
from datetime import date, datetime
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[1]))  # agent/ -> import domain.mms

from domain.mms import prompts
from domain.mms.client import Anchor

FRESH = Anchor(date(2026, 12, 8), datetime(2026, 12, 8, 14, 40, 13), datetime(2026, 12, 9, 8, 0, 0))
STALE = Anchor(date(2026, 12, 8), datetime(2026, 12, 8, 14, 40, 13), datetime(2026, 12, 10, 15, 0, 0))
NO_EXTRACT = Anchor(date(2026, 12, 8), datetime(2026, 12, 8, 14, 40, 13), None)


def test_forbidden_claim_rules_present():
    p = prompts.SYSTEM_PROMPT
    for needle in ("MTTR", "OTP", "đúng hạn", "performance_pct", "basis='STATUS'"):
        assert needle in p


def test_anchor_injected_not_session_date():
    ctx = prompts.data_context(FRESH)
    assert "2026-12-08" in ctx and "2026-12-07" in ctx and "2026-11" in ctx
    assert "2026-12-02" in ctx  # 7 ngày qua: 2026-12-02..2026-12-08
    assert "Số liệu đến" in ctx or "data_max_at" in ctx
    assert "Mốc dữ liệu (data as-of)" in ctx
    assert "extracted_at" in ctx


def test_stale_warning_only_when_gap_over_24h():
    assert "dữ liệu có thể đã cũ" not in prompts.data_context(FRESH)
    assert "dữ liệu có thể đã cũ" not in prompts.data_context(NO_EXTRACT)
    assert "dữ liệu có thể đã cũ" in prompts.data_context(STALE)


def test_system_prompt_has_no_hardcoded_date():
    assert "2026-" not in prompts.SYSTEM_PROMPT


def test_role_tool_and_relative_date_rules_present():
    p = prompts.SYSTEM_PROMPT
    for needle in (
        "chỉ đọc",
        "không ghi",
        "tool",
        "hôm qua",
        "tháng trước",
        "7 ngày qua",
        "YYYY-MM-DD",
        "không hỏi người dùng về định dạng ngày",
    ):
        assert needle in p


def test_identity_and_linkage_rules_present():
    p = prompts.SYSTEM_PROMPT
    for needle in (
        "resolve_basis",
        "status_label",
        "user_id",
        "qty",
        "quality_pct",
        "task bảo trì",
        "work order",
        "chưa lấy được số liệu",
        "Số liệu đến <data_max_at>",
    ):
        assert needle in p


def test_pm_overdue_call_once_rule_present():
    assert "get_pm_overdue đúng một lần" in prompts.SYSTEM_PROMPT


def test_work_order_pm_link_refusal_rule_present():
    p = prompts.SYSTEM_PROMPT
    assert "không thể xác định" in p
    assert "không nối work order với task" in p


def test_on_time_rate_caveat_rule_present():
    assert "không phải tỉ lệ đúng hạn" in prompts.SYSTEM_PROMPT


def test_search_machines_call_once_rule_present():
    assert "gọi đúng một lần với bộ lọc phù hợp nhất" in prompts.SYSTEM_PROMPT


def test_system_prompt_hides_model_name():
    p = prompts.SYSTEM_PROMPT
    assert "không nêu tên model" in p
    assert "trợ lý tra cứu dữ liệu máy sản xuất MMS" in p


def test_data_context_omits_extracted_at_when_absent():
    ctx = prompts.data_context(NO_EXTRACT)
    assert "extracted_at=" not in ctx
    assert "2026-12-08T14:40:13" in ctx


def test_normalize_language_table():
    for value in ("ja", "JP", "japanese", "日本語", "日本", " Ja ", "JAPANESE"):
        assert prompts.normalize_language(value) == "ja", value
    for value in ("vi", "vi-VN", "VI-VN", "vietnamese", "tiếng việt", "Tiếng Việt"):
        assert prompts.normalize_language(value) == "vi", value
    for value in ("en", None, "", "  ", "fr"):
        assert prompts.normalize_language(value) == "vi", value


def test_language_context_vi_empty_ja_japanese():
    assert prompts.language_context("vi") == ""
    ja = prompts.language_context("ja")
    assert "日本語" in ja
    assert ja == (
        "\nNgôn ngữ trả lời: tiếng Nhật (日本語)。Hãy viết toàn bộ câu trả lời cuối "
        "bằng tiếng Nhật, trừ mã máy, mã trạng thái, tên tool và số liệu giữ nguyên. "
        "Dòng mới nhất dữ liệu vẫn phải có (bản tiếng Nhật do guard thêm)."
    )
