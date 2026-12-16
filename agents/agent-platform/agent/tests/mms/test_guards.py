"""MMS guards/context/intents (S3 Task 2): freshness line, unavailable note,
thread anchor retention, read whitelist.

No network: fake client / FakeViewsSession only.
"""
import json
import sys
from datetime import date, datetime
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[1]))  # agent/ -> import domain.mms
sys.path.insert(0, str(_HERE))  # tests/mms/ -> import fakes

from domain.mms.client import Anchor, MmsViewClient
from domain.mms.context import Ctx, new_ctx, refresh_anchor
from domain.mms.guards import (
    UNAVAILABLE_PHRASE,
    ensure_freshness,
    ensure_unavailable_note,
    freshness_line,
    is_unavailable_note,
    strip_model_name,
)
from domain.mms.intents import READ_WHITELIST, route_hint
from domain.mms.tools.registry import TOOLS
from fakes import FakeViewsSession

ANCHOR = Anchor(date(2026, 12, 8), datetime(2026, 12, 8, 14, 40, 13), datetime(2026, 12, 9, 8, 0, 0))
FIX = _HERE / "fixtures"


def _anchor_payload() -> dict:
    return json.loads((FIX / "anchor.json").read_text(encoding="utf-8"))


def _envelopes() -> dict:
    return json.loads((FIX / "envelopes.json").read_text(encoding="utf-8"))


class _OkClient:
    def get_anchor(self):
        return ANCHOR


def test_freshness_appended_once():
    assert freshness_line(ANCHOR) == "Số liệu đến 2026-12-08 14:40."
    once = ensure_freshness("Máy chạy.", ANCHOR)
    assert once.endswith("Số liệu đến 2026-12-08 14:40.")
    assert ensure_freshness(once, ANCHOR) == once


def test_freshness_skipped_without_anchor_and_when_present():
    assert freshness_line(None) == ""
    assert ensure_freshness("Máy chạy.", None) == "Máy chạy."
    present = "Máy chạy.\n\nSố liệu đến 2026-12-08 14:40."
    assert ensure_freshness(present, ANCHOR) == present


def test_unavailable_note_appended_only_when_flagged():
    assert UNAVAILABLE_PHRASE == "chưa lấy được số liệu"
    assert ensure_unavailable_note("Máy chạy.", False) == "Máy chạy."
    flagged = ensure_unavailable_note("Máy chạy.", True)
    assert UNAVAILABLE_PHRASE in flagged
    assert is_unavailable_note(flagged) is True
    assert is_unavailable_note("Máy chạy.") is False
    assert ensure_unavailable_note(flagged, True) == flagged


def test_freshness_ja_line_and_idempotent():
    assert freshness_line(ANCHOR, lang="ja") == "データ時点: 2026-12-08 14:40"
    once = ensure_freshness("Máy chạy.", ANCHOR, lang="ja")
    assert "データ時点: 2026-12-08 14:40" in once
    assert "Số liệu đến" not in once
    assert ensure_freshness(once, ANCHOR, lang="ja") == once
    # JA marker also counts as present for the default (vi) guard.
    assert ensure_freshness(once, ANCHOR) == once


def test_unavailable_note_ja():
    flagged = ensure_unavailable_note("Máy chạy.", True, lang="ja")
    assert "データを取得できませんでした" in flagged
    assert is_unavailable_note(flagged) is True
    assert ensure_unavailable_note(flagged, True, lang="ja") == flagged
    assert is_unavailable_note("データを取得できませんでした。") is True
    assert ensure_unavailable_note("Máy chạy.", False, lang="ja") == "Máy chạy."


def test_strip_model_name_self_introduction():
    assert (
        strip_model_name(
            "Xin chào! Tôi là vtea-1.2, trợ lý tra cứu dữ liệu máy sản xuất MMS.",
            model="vtea-1.2",
        )
        == "Xin chào! Tôi là trợ lý tra cứu dữ liệu máy sản xuất MMS."
    )


def test_strip_model_name_noop_cases():
    assert (
        strip_model_name(
            "Tôi là trợ lý tra cứu dữ liệu máy sản xuất MMS.", model="vtea-1.2"
        )
        == "Tôi là trợ lý tra cứu dữ liệu máy sản xuất MMS."
    )
    text = "Máy E201-01 đang chạy.\n\nSố liệu đến 2026-12-08 14:40."
    assert strip_model_name(text, model="vtea-1.2") == text


def test_strip_model_name_standalone_occurrence():
    result = strip_model_name("Mô hình vtea-1.2 trả lời.", model="vtea-1.2")
    assert result == "Mô hình trả lời."
    assert "  " not in result
    assert " ." not in result


def test_ctx_anchor_refresh_and_retention():
    ctx = new_ctx("t1")
    assert isinstance(ctx, Ctx)
    assert ctx.thread_id == "t1"
    assert ctx.anchor is None
    assert ctx.tool_unavailable is False

    assert refresh_anchor(ctx, _OkClient()) is ANCHOR
    assert ctx.anchor is ANCHOR

    down_session = FakeViewsSession(
        envelopes=_envelopes(), anchor=_anchor_payload(), fail_status=503
    )
    down_client = MmsViewClient(base_url="http://x", api_key="SECRET", session=down_session)
    assert refresh_anchor(ctx, down_client) is ANCHOR
    assert ctx.anchor is ANCHOR

    fresh_ctx = new_ctx("t2")
    assert refresh_anchor(fresh_ctx, down_client) is None
    assert fresh_ctx.anchor is None


def test_read_whitelist_is_all_tools():
    assert set(READ_WHITELIST) == set(TOOLS)
    assert len(READ_WHITELIST) == 11
    assert route_hint("Máy E201-01 hôm qua dừng bao lâu?") is None


def test_get_pm_overdue_has_step_label():
    from domain.mms.streaming import step_label

    assert step_label("get_pm_overdue") == "Đếm task quá hạn"
