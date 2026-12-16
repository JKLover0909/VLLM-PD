"""005 Q-H: câu hỏi làm rõ máy không bị ép gọi tool / fallback."""
from domain.msm import guards
from domain.msm.guards import is_clarifying, should_nudge


def test_is_clarifying_matches():
    assert is_clarifying("Ý bạn là máy May11?", [])
    assert is_clarifying("Có phải bạn muốn kiểm tra máy MM-01?", [])
    assert is_clarifying("Hệ thống tìm thấy các máy sau: May11, May12. Bạn muốn chọn máy nào?", [])


def test_is_clarifying_ignores_normal_answers():
    assert not is_clarifying("Máy May11 đang hoạt động bình thường.", [])
    assert not is_clarifying("Tổng số thiết bị là 5.", [])


def test_is_clarifying_rejects_linked_id():
    assert not is_clarifying("Ý bạn là máy May11?", ["May11"])


def test_is_clarifying_rejects_data_claim_and_claims():
    assert not is_clarifying("Có 3 máy quá hạn. Xem chi tiết?", [])
    assert not is_clarifying('Bạn đã soạn thao tác. Gõ "xác nhận" để thực hiện?', [])
    assert not is_clarifying("Bạn muốn làm gì? " + "x" * 300 + "?", [])


def test_answer_is_not_clarifying_when_empty():
    assert not is_clarifying("", [])


def test_should_nudge_skips_clarifying_answer():
    assert should_nudge("hiệu chuẩn", "Bạn muốn hiệu chuẩn cho máy nào?", []) is False


def test_should_nudge_still_flags_data_claim_question():
    assert should_nudge("máy nào quá hạn", "Có 3 máy quá hạn. Xem chi tiết?", []) is True


def test_should_nudge_still_flags_linked_question():
    assert should_nudge("Nhập hiệu chuẩn cho máy May9", "Ý bạn là máy May9?", ["May9"]) is True


def test_should_nudge_still_forces_create_turn():
    assert should_nudge("thêm cho tôi một thiết bị mới", "Bạn muốn thêm máy nào?", []) is True


def test_fake_action_allows_no_tool_clarifying_answer():
    out = {"answer": "Bạn muốn hiệu chuẩn cho máy nào?", "tool_calls": [], "pending_ids": []}
    assert guards.fake_action("hiệu chuẩn", out, linked=[]) is False


def test_fake_action_claim_branch_still_flags_question():
    out = {"answer": 'Bạn đã soạn thao tác. Gõ "xác nhận" để thực hiện?',
           "tool_calls": [], "pending_ids": []}
    assert guards.fake_action("chuyển máy May9 sang Scrap", out, linked=[]) is True
