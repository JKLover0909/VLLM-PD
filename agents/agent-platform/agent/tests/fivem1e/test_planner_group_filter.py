import pytest

from domain.fivem1e.intents import plan_tool_calls


def _pairs(specs: list[dict]) -> list[tuple[str, dict]]:
    return [(spec["tool"], spec["args"]) for spec in specs]


def _count(**args) -> list[tuple[str, dict]]:
    return [("count_reports", args)]


ROUTED = [
    ("Bộ phận nào đang có báo cáo bị kẹt", _count(group_by="department", waiting=True)),
    ("bo phan nao dang co bao cao bi ket", _count(group_by="department", waiting=True)),
    ("Bộ phận nào đang có báo cáo bị kẹt?", _count(group_by="department", waiting=True)),
    ("Phòng ban nào có nhiều báo cáo tồn đọng nhất", _count(group_by="department", waiting=True)),
    ("Hạng nào có nhiều báo cáo đang chờ nhất", _count(group_by="rank", waiting=True)),
    ("Bộ phận nào có nhiều báo cáo đang chờ xử lý nhất", _count(group_by="department", waiting=True)),
    ("Bước nào có nhiều báo cáo hạng A nhất", _count(group_by="waiting_step", rank="A", waiting=True)),
    ("Bước nào đang có nhiều báo cáo nhất", _count(group_by="waiting_step", waiting=True)),
    ("Loại thay đổi nào có nhiều báo cáo của bộ phận C04", _count(group_by="change_type", department="C04")),
    ("Bộ phận nào có nhiều báo cáo nhất", _count(group_by="department")),
    ("Bộ phận nào có nhiều báo cáo hạng B đang chờ bước 12 nhất",
     _count(group_by="department", rank="B", waiting_step="12")),
    ("Thống kê báo cáo hạng B theo bộ phận", _count(group_by="department", rank="B")),
    ("Đếm báo cáo đang chờ theo bộ phận", _count(group_by="department", waiting=True)),
    ("Đếm báo cáo bị kẹt theo hạng", _count(group_by="rank", waiting=True)),
]

REFUSED = [
    "Bộ phận nào có báo cáo bị kẹt tháng 12",
    "Bộ phận nào có báo cáo chưa xong bước 5",
    "Bộ phận nào và hạng nào nhiều báo cáo nhất",
    "Bộ phận nào có báo cáo kết quả kém",
    "Bộ phận nào có báo cáo hạng A hoặc B",
    "Bộ phận nào có nhiều báo cáo của bộ phận C04",
    "Bộ phận nào có báo cáo đã xong nhiều nhất",
    "Bước nào có nhiều báo cáo đang chờ bước 5",
    "Bộ phận nào có báo cáo về khuôn ép",
    "Bộ phận nào có báo cáo DRBFM bị kẹt",
    "Đếm báo cáo bị kẹt theo bộ phận và hạng",
]


@pytest.mark.parametrize("question,expected", ROUTED)
def test_group_filter_question_routes_one_count_call(question, expected):
    assert _pairs(plan_tool_calls(question, [])) == expected


@pytest.mark.parametrize("question", REFUSED)
def test_group_filter_doubt_routes_nothing(question):
    assert plan_tool_calls(question, []) == []


@pytest.mark.parametrize("question", ["Bộ phận nào có báo cáo kết quả kém", "Báo cáo nào đang chậm tiến độ?",
                                      "Đếm báo cáo hạng B đang chờ bước nào"])
def test_trap_sentences_route_nothing(question):
    assert plan_tool_calls(question, []) == []


def test_group_question_is_not_routed_as_followup():
    ids = ["PCB_5M1E_20260106_0200", "PCB_5M1E_20260107_0400"]
    assert _pairs(plan_tool_calls("Bộ phận nào đang có báo cáo bị kẹt", ids)) == _count(
        group_by="department", waiting=True)
