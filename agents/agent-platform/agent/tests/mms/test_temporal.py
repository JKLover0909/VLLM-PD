"""MMS temporal resolver (S1 Task 3): anchor-relative date ranges.

No network, no datetime.now(): every date derives from a fixed Anchor.
"""
import sys
from datetime import date, datetime
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[1]))  # agent/ -> import domain.mms

from domain.mms.client import Anchor
from domain.mms.temporal import month_of, parse_day, relative_range


A = Anchor(date(2026, 12, 8), datetime(2026, 12, 8, 14, 40, 13), None)


def test_last_month_uses_anchor_not_today():
    assert relative_range("last_month", A) == (date(2026, 11, 1), date(2026, 11, 30))


def test_yesterday_and_last_7d():
    assert relative_range("yesterday", A) == (date(2026, 12, 7), date(2026, 12, 7))
    assert relative_range("last_7d", A) == (date(2026, 12, 2), date(2026, 12, 8))


def test_today_and_this_month():
    assert relative_range("today", A) == (date(2026, 12, 8), date(2026, 12, 8))
    assert relative_range("this_month", A) == (date(2026, 12, 1), date(2026, 12, 8))


def test_month_of_offset_year_rollover():
    jan = Anchor(date(2026, 1, 15), datetime(2026, 1, 15, 9, 0, 0), None)
    assert month_of(jan, -1) == "2025-12"
    assert month_of(jan, 1) == "2026-02"
    assert month_of(jan) == "2026-01"
    assert month_of(A) == "2026-12"
    assert month_of(A, 1) == "2027-01"


def test_parse_day_strict():
    assert parse_day("2026-12-08") == date(2026, 12, 8)
    for bad in (
        "2026-12-8",
        "08/12/2026",
        "2026-13-01",
        "",
        "2026-12-08T14:40:13",
        "2026-12-08 14:40:13",
        None,
        20261208,
        date(2026, 12, 8),
    ):
        with pytest.raises(ValueError):
            parse_day(bad)


def test_unknown_kind_raises():
    for bad in ("tomorrow", "last_week", "", "LAST_MONTH"):
        with pytest.raises(ValueError):
            relative_range(bad, A)
