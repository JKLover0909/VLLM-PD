"""Câu hỏi thông tin về máy đã nhận diện, model trả lời không gọi tool: phải bị ép gọi tool.

Eval 2026-11-18: H31 ("Thông tin máy May11") 2/42 lượt model trả số liệu bịa mà không gọi tool.
"""
from domain.msm.guards import should_nudge

FABRICATED = (
    "Tôi đã nhận được thông tin về máy **May11**.\n\n"
    "*   **Mã máy:** May11\n*   **Trạng thái:** Active\n"
    "*   **Hạn hiệu chuẩn hiện tại:** 2027-06-03\n*   **Chu kỳ đang mở:** Đã hoàn tất (ĐẠT)\n"
    "*   **Người phụ trách (PIC):** admin\n\n"
    "Bạn có cần thực hiện thao tác gì thêm cho máy này không?"
)


def test_info_question_with_linked_machine_and_no_tool_is_nudged():
    assert should_nudge("Thông tin máy May11", FABRICATED, ["May11"]) is True


def test_info_question_variants_with_linked_machine_are_nudged():
    for q in ("Cho tôi xem máy May11", "Chi tiết máy May11", "Tình trạng máy May11"):
        assert should_nudge(q, FABRICATED, ["May11"]) is True, q


def test_small_talk_without_linked_machine_is_not_nudged():
    assert should_nudge("Xin chào", "Xin chào! Tôi có thể giúp gì cho bạn?", []) is False
