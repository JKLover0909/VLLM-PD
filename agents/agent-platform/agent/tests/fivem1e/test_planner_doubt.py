import pytest

from domain.fivem1e.intents import plan_tool_calls


def _pairs(specs: list[dict]) -> list[tuple[str, dict]]:
    return [(spec["tool"], spec["args"]) for spec in specs]


# D14: a qualifier no planned call applies means the planner routes nothing.
UNAPPLIED = [
    "Có bao nhiêu báo cáo đang chờ",
    "Liệt kê báo cáo hạng B đang chờ",
    "Liệt kê báo cáo mới nhất của bộ phận Ép",
    "Liệt kê báo cáo hạng A mới nhất",
    "Liệt kê 3 báo cáo mới nhất",
    "3 báo cáo mới nhất",
    "Liệt kê báo cáo hạng A hoặc B",
    "Liệt kê báo cáo hạng A và B",
    "Liệt kê báo cáo bộ phận C04 và C05",
    "Liệt kê báo cáo bộ phận C04, C05",
    "Đếm báo cáo theo hạng tháng 12",
    "Đếm báo cáo theo hạng năm 2025",
    "Liệt kê báo cáo hạng A năm nay",
    "Liệt kê báo cáo hạng A đã phát hành",
    "Đếm báo cáo đã phát hành theo hạng",
    "Tìm báo cáo về khuôn ép tháng 12",
]

CONTROL = [
    ("Đếm báo cáo theo hạng", [("count_reports", {"group_by": "rank"})]),
    ("Liệt kê báo cáo hạng A", [("list_reports", {"rank": "A"})]),
    ("Tìm báo cáo về khuôn ép", [("search_reports", {"keyword": "khuon ep"})]),
    ("Cho tôi xem báo cáo mới nhất", [("search_reports", {"keyword": ""})]),
    ("Liệt kê báo cáo hạng B và bộ phận C04", [("list_reports", {"rank": "B", "department": "C04"})]),
    ("Liệt kê báo cáo hạng B đang chờ bước 12", [("list_reports", {"rank": "B", "waiting_step": "12"})]),
    ("Thống kê báo cáo theo bước đang chờ", [("count_reports", {"group_by": "waiting_step"})]),
    ("Đếm báo cáo theo hạng và DRBFM",
     [("count_reports", {"group_by": "drbfm"}), ("count_reports", {"group_by": "rank"})]),
]


@pytest.mark.parametrize("question", UNAPPLIED)
def test_unapplied_qualifier_routes_nothing(question):
    assert plan_tool_calls(question, []) == []


@pytest.mark.parametrize("question,expected", CONTROL)
def test_control_sentences_still_route(question, expected):
    assert _pairs(plan_tool_calls(question, [])) == expected


def test_broad_waiting_rule_survives_status_check():
    assert _pairs(plan_tool_calls("Có bao nhiêu báo cáo đang chờ", [], broad=True)) == [
        ("count_reports", {"group_by": "waiting_step"})
    ]
    assert plan_tool_calls("Liệt kê báo cáo hạng A tháng 12", [], broad=True) == []


NEGATED = [
    "Có bao nhiêu báo cáo không bỏ qua bước 11",
    "Báo cáo nào chưa được duyệt ở bước 3",
]


@pytest.mark.parametrize("question", NEGATED)
def test_negated_status_routes_nothing(question):
    assert plan_tool_calls(question, []) == []
    assert plan_tool_calls(question, [], broad=True) == []


def test_not_reached_status_is_not_a_negation():
    assert _pairs(plan_tool_calls("Báo cáo nào chưa tới bước 20", [])) == [
        ("list_reports_by_step", {"step_id": 20, "status": "0"})
    ]


KEYWORDS = [
    ("Tìm báo cáo về khuôn ép giúp mình với", "khuon ep"),
    ("Tìm báo cáo về khuôn ép nhé", "khuon ep"),
    ("Tìm báo cáo về khuôn ép đi", "khuon ep"),
    ("Tìm báo cáo về Hot press ạ", "hot press"),
    ("Tìm báo cáo về máy mới nhé", "may moi"),
    ("Tìm theo từ khóa làm sạch giùm mình nha", "lam sach"),
    ("Tìm báo cáo về Line A", "line a"),
    ("Tìm báo cáo về linh kiện nhỏ", "linh kien nho"),
    ("Tìm báo cáo về máy hàn di động", "may han di dong"),
]


@pytest.mark.parametrize("question,keyword", KEYWORDS)
def test_keyword_stops_at_filler_words(question, keyword):
    assert _pairs(plan_tool_calls(question, [])) == [("search_reports", {"keyword": keyword})]


@pytest.mark.parametrize("question", [
    "Tìm báo cáo về khuôn ép của bộ phận Ép",
    "Tìm báo cáo về vật liệu và khuôn",
    "Tìm báo cáo về khuôn ép giúp mình với ạ hạng A",
    "Tìm báo cáo về khuôn ép giúp mình ở bộ phận Ép",
    "Tìm báo cáo về khuôn ép giúp mình loại mới",
])
def test_keyword_with_scope_words_routes_nothing(question):
    assert plan_tool_calls(question, []) == []
