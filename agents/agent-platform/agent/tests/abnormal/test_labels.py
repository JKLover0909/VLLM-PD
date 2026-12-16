"""Unit tests cho Vietnamese label mapping (design D2, task A0)."""
from domain.abnormal.labels import level_label, status_label, step_label


def test_status_2_is_late_stage_in_progress():
    assert status_label("2") == "Đang xử lý (giai đoạn cuối)"


def test_status_known_codes():
    assert status_label(1) == "Đang xử lý"
    assert status_label("3") == "Hoàn thành"


def test_level_b_stays_b():
    assert level_label("B") == "B"


def test_machine_level_c1_is_labelled():
    assert level_label("C1") == "C-1"
    assert level_label("C2") == "C-2"
    assert level_label("C-1") == "C-1"


def test_unknown_values_pass_through_unchanged():
    assert status_label("X") == "X"
    assert step_label("SomeNewStep") == "SomeNewStep"
    assert level_label("Z-9") == "Z-9"


def test_step_known_values():
    assert step_label("Register") == "Khai báo"
    assert step_label("Approve") == "Nghiệm thu"
