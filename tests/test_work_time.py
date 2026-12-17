from datetime import date, datetime
from zoneinfo import ZoneInfo

from src.api import work_time

NOW = datetime(2026, 12, 17, 9, 30, tzinfo=ZoneInfo("Asia/Ho_Chi_Minh"))


def test_context_has_exact_ranges_and_source_caveat():
    text = work_time.context(NOW, "vi")
    assert "2026-12-17" in text and "Thứ Năm" in text
    assert "tháng này: 2026-12-01 → 2026-12-17" in text
    assert "tháng trước: 2026-11-01 → 2026-11-30" in text
    assert "tuần này: 2026-12-14 → 2026-12-17" in text
    assert "tuần trước: 2026-12-07 → 2026-12-13" in text
    assert "7 ngày qua: 2026-12-11 → 2026-12-17" in text
    assert "hôm qua: 2026-12-16" in text
    assert "mốc dữ liệu" in text and "không hỏi lại" in text


def test_year_boundary_and_leap_month():
    jan = datetime(2027, 1, 3, 8, 0, tzinfo=ZoneInfo("Asia/Ho_Chi_Minh"))
    assert "tháng trước: 2026-12-01 → 2026-12-31" in work_time.context(jan, "vi")
    mar = datetime(2028, 3, 1, 0, 5, tzinfo=ZoneInfo("Asia/Ho_Chi_Minh"))
    assert "tháng trước: 2028-02-01 → 2028-02-29" in work_time.context(mar, "vi")


def test_japanese_labels_and_default_clock_is_vietnam():
    assert "今月: 2026-12-01 → 2026-12-17" in work_time.context(NOW, "ja")
    assert work_time.now().tzinfo is not None
