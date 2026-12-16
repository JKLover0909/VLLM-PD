"""MMS status/error labels (S1 Task 4): display fallback, never guess names.

No network. Unnamed statuses show their code; unnamed errors show
``resolve_basis`` (design rules R3/R4).
"""
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[1]))  # agent/ -> import domain.mms

from domain.mms.labels import error_label, reason_label, status_label


def test_unnamed_status_shows_code_not_guess():
    assert status_label("", "3") == "mã trạng thái 3 (hệ thống chưa có tên chính thức)"
    assert status_label(None, 3) == "mã trạng thái 3 (hệ thống chưa có tên chính thức)"
    assert status_label("Đang xử lý", "3") == "Đang xử lý"
    assert status_label("  ", "") == "mã trạng thái (trống) (hệ thống chưa có tên chính thức)"


def test_unnamed_status_none_code_is_empty():
    assert status_label("", None) == "mã trạng thái (trống) (hệ thống chưa có tên chính thức)"
    assert status_label(None, "") == "mã trạng thái (trống) (hệ thống chưa có tên chính thức)"


def test_named_status_returned_unchanged():
    assert status_label("  Đang xử lý  ", "3") == "  Đang xử lý  "


def test_unnamed_error_shows_basis():
    assert "AMBIGUOUS_NAME" in error_label({"error_name": None, "resolve_basis": "AMBIGUOUS_NAME"})
    assert error_label({"error_name": "Lỗi cảm biến"}) == "Lỗi cảm biến"
    assert "không rõ" in error_label({})


def test_reason_label_is_error_label_alias():
    row = {"error_name": None, "resolve_basis": "AMBIGUOUS_NAME"}
    assert reason_label(row) == error_label(row)
    assert reason_label({"error_name": "Lỗi cảm biến"}) == "Lỗi cảm biến"
