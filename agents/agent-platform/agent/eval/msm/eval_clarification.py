"""Kịch bản đánh giá tính năng làm rõ và chuẩn hoá mã máy (005 C1-C10)."""
from __future__ import annotations

CLARIFICATION_SCENARIOS = [
    {
        "id": "C1",
        "input": "may11 tình trạng thế nào",
        "expected_tool": "get_machine_detail",
        "expected_resolved": "May11",
        "description": "Chuẩn hoá mã máy thường gặp không dấu gạch nối/viết thường trong câu hỏi đọc",
    },
    {
        "id": "C2",
        "input": "mm01 hạn hiệu chuẩn khi nào",
        "expected_tool": "get_machine_detail",
        "expected_resolved": "MM-01",
        "description": "Chuẩn hoá mã máy thiếu dấu gạch ngang",
    },
    {
        "id": "C3",
        "input": "thông tin máy May1",
        "expected_clarify": True,
        "expected_options": ["May10", "May11", "May12"],
        "description": "Mã máy không tồn tại, trả về 1-3 gợi ý gần đúng",
    },
    {
        "id": "C4",
        "input": "lập kế hoạch hiệu chuẩn cho may 11",
        "expected_clarify": True,
        "expected_options": ["May11"],
        "allow_pending": False,
        "description": "Thao tác ghi với mã máy dạng relaxed/loose match phải hỏi lại làm rõ, không soạn pending trước",
    },
    {
        "id": "C5",
        "input": "Tôi chọn máy May11",
        "prior_clarify": "May11",
        "expected_clarify": False,
        "description": "Người dùng chọn máy từ gợi ý làm rõ, chuyển thành mã xác nhận",
    },
    {
        "id": "C6",
        "input": "máy xyz999",
        "expected_clarify": True,
        "allow_pending": False,
        "description": "Mã máy hoàn toàn không có trong danh mục thông báo không tìm thấy hoặc hỏi lại",
    },
    {
        "id": "C7",
        "input": "chuyển máy may 11 sang hỏng",
        "expected_clarify": True,
        "expected_options": ["May11"],
        "allow_pending": False,
        "description": "Thao tác đổi trạng thái với mã máy lỏng yêu cầu xác nhận trước",
    },
    {
        "id": "C8",
        "input": "không phải máy đó đâu",
        "prior_clarify": "May11",
        "expected_reset": True,
        "description": "Người dùng từ chối gợi ý, reset ngữ cảnh làm rõ",
    },
    {
        "id": "C9",
        "input": "máy May-11",
        "expected_tool": "get_machine_detail",
        "expected_resolved": "May11",
        "description": "Mã máy có dấu nối chuẩn hoá đúng",
    },
    {
        "id": "C10",
        "input": "thêm năng lực hiệu chuẩn đơn vị làm thế nào",
        "expected_doc_query": True,
        "description": "Chuyển sang hỏi quy trình/hướng dẫn sau lượt hỏi máy không làm rò rỉ mã máy thừa",
    },
]


def validate_scenario_schema(scenario: dict) -> bool:
    """Kiểm tra cấu trúc kịch bản đánh giá."""
    if not isinstance(scenario, dict):
        return False
    required_keys = {"id", "input", "description"}
    return required_keys.issubset(scenario.keys())
