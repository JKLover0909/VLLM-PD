"""Relative month phrase resolution."""
import datetime

from agent_core.resolution.temporal import resolve_relative_month


def test_resolve_relative_month():
    ref = datetime.datetime(2026, 11, 6)
    assert resolve_relative_month("tháng này", ref) == "2026-11"
    assert resolve_relative_month("tháng trước", ref) == "2026-10"
    assert resolve_relative_month("tháng sau", ref) == "2026-12"
    assert resolve_relative_month("tháng vừa rồi", ref) == "2026-10"
    assert resolve_relative_month("tháng qua", ref) == "2026-10"
    assert resolve_relative_month("tháng tới", ref) == "2026-12"


def test_resolve_relative_month_year_boundary():
    jan = datetime.datetime(2026, 1, 15)
    assert resolve_relative_month("tháng trước", jan) == "2025-12"
    dec = datetime.datetime(2025, 12, 20)
    assert resolve_relative_month("tháng sau", dec) == "2026-01"


def test_resolve_non_relative():
    ref = datetime.datetime(2026, 11, 6)
    assert resolve_relative_month("tháng 10", ref) is None
    assert resolve_relative_month("2026-10", ref) is None
    assert resolve_relative_month("máy May11", ref) is None
