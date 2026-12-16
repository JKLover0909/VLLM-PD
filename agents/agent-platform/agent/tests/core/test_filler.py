"""Filler stripping with leading framing and non-empty preservation."""
from agent_core.resolution.filler import strip_fillers

TRAILING = ("thôi", "nhé", "nha", "đi", "được không", "ạ")
LEADING = ("chỉ", "tra", "tìm", "kiểm tra", "cho tôi xem", "cho tôi tìm")


def test_strip_fillers_trailing():
    assert strip_fillers("nguyễn thị thanh thôi", trailing=TRAILING) == "nguyễn thị thanh"
    assert strip_fillers("May11 nhé ạ", trailing=TRAILING) == "May11"
    assert strip_fillers("xem máy May11 được không", trailing=TRAILING) == "xem máy May11"


def test_strip_fillers_leading_and_framing():
    assert strip_fillers("chỉ nguyễn thị thanh thôi", trailing=TRAILING, leading=LEADING) == "nguyễn thị thanh"
    assert strip_fillers("tìm nguyễn thị thanh", trailing=TRAILING, leading=LEADING) == "nguyễn thị thanh"
    assert strip_fillers("cho tôi xem máy May11 nhé", trailing=TRAILING, leading=LEADING) == "máy May11"


def test_strip_fillers_preserves_empty_guard():
    # If stripping leaves nothing, return original stripped string
    assert strip_fillers("thôi", trailing=TRAILING) == "thôi"
    assert strip_fillers("chỉ", trailing=TRAILING, leading=LEADING) == "chỉ"
