import pytest

from domain.msm import actions, extract


def test_parse_and_format_periods_roundtrip():
    s = "2:1798131600,1:1765213200"
    m = actions.parse_periods(s)
    assert m == {1: 1765213200, 2: 1798131600}
    assert actions.format_periods(m) == "1:1765213200,2:1798131600"


def test_parse_periods_legacy_and_empty():
    assert actions.parse_periods("100,200") == {1: 100, 2: 200}
    assert actions.parse_periods(None) == {} and actions.parse_periods("") == {}


@pytest.mark.parametrize("raw,expected", [
    ("Ngày hiệu chuẩn: 04/11/2026", "2026-11-04"),
    ("2026年11月4日", "2026-11-04"),
    ("Date of calibration: Nov. 4, 2026", "2026-11-04"),
    ("2026-11-04", "2026-11-04"),
    ("không có ngày", None),
    (None, None),
])
def test_norm_date(raw, expected):
    assert extract.norm_date(raw) == expected


def test_cross_check_flags_serial_mismatch_and_missing_date():
    w = extract.cross_check({"serial": "A1", "model": "M"}, {"serialNumber": "B2", "model": "m"})
    assert any("serial" in x for x in w) and any("ngày hiệu chuẩn" in x for x in w)
    assert not any("model" in x for x in w)                  # so sánh không phân biệt hoa thường
