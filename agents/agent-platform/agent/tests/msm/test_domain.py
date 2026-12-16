"""Quy tắc trạng thái hiển thị — phải khớp msm-machine-list.js:_handleStatus."""
import datetime as dt

import pytest

from domain.msm import config, rules as domain

TODAY = dt.date(2026, 11, 4)


def due(days: int) -> int:
    d = dt.datetime.combine(TODAY + dt.timedelta(days=days), dt.time(), domain.TZ)
    return int(d.timestamp())


@pytest.mark.parametrize("base,days,expected", [
    ("Not due yet", -1, "Overdue"),
    ("Start calibration", 0, "Expiring soon"),
    ("Expiring soon", config.EXPIRING_DAYS, "Expiring soon"),
    ("Overdue", config.EXPIRING_DAYS + 1, "Start calibration"),
    ("Not due yet", 400, "Start calibration"),
])
def test_display_status_recomputed_for_base_statuses(base, days, expected):
    assert domain.display_status({"calibrationStatus": base, "nextCalibration": due(days)}, TODAY) == expected


def test_missing_due_date_is_overdue():
    assert domain.display_status({"calibrationStatus": "Start calibration"}, TODAY) == "Overdue"


@pytest.mark.parametrize("base", ["In progress", "No need calibration", "Completed"])
def test_other_statuses_kept_as_is_even_if_past_due(base):
    # Hành vi của web: "In progress" quá hạn KHÔNG hiện Overdue (insight I1, doc 14)
    assert domain.display_status({"calibrationStatus": base, "nextCalibration": due(-300)}, TODAY) == base


def test_first_calibrated_flag_is_ignored_like_frontend():
    m = {"calibrationStatus": "Not due yet", "nextCalibration": due(100), "isFirstCalibrated": "N"}
    assert domain.display_status(m, TODAY) == "Start calibration"


@pytest.mark.parametrize("s", ["2026-11-04", "04/11/2026", "04-11-2026"])
def test_parse_date_formats(s):
    assert domain.to_date(domain.parse_date(s)) == "2026-11-04"


def test_parse_date_invalid_raises_value_error():
    with pytest.raises(ValueError):
        domain.parse_date("31/31/2026")


@pytest.mark.parametrize("start,months,expected", [
    ("2026-01-31", 1, "2026-02-28"),
    ("2026-11-04", 12, "2027-11-04"),
    ("2026-08-31", 6, "2027-02-28"),
])
def test_add_months_clamps_day(start, months, expected):
    assert domain.to_date(domain.add_months(domain.parse_date(start), months)) == expected


def test_machine_view_renames_due_date_field():
    v = domain.machine_view({"machineId": "X", "calibrationStatus": "Not due yet", "nextCalibration": due(10)})
    assert "nextCalibration" not in v and v["currentDueDate"] and v["displayStatus"] == "Expiring soon"


def test_fold_strips_marks_and_d_stroke():
    assert domain._fold("Đường dẫn ĐO") == "duong dan do"
    assert domain._fold("  Hiệu Chuẩn ") == "hieu chuan"
    assert domain.normalize_month("tháng 11")[-2:] == "11"

