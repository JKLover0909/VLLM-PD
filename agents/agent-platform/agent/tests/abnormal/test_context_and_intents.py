from domain.abnormal import context, intents


def test_ordinal_year_phrase_not_misread():
    ids, hints = context.resolve_turn("báo cáo năm nay có gì", ["Q0202-06-20261101-0001"])
    assert ids == []
    assert hints == []


def test_ordinal_and_demonstrative_resolution():
    entities = ["Q0202-06-20261101-0001", "Q0202-07-20261101-0002"]
    ids, hints = context.resolve_turn("xem chi tiết phiếu thứ 2", entities)
    assert ids == ["Q0202-07-20261101-0002"]
    assert any("Q0202-07-20261101-0002" in h for h in hints)

    ids2, _ = context.resolve_turn("tiến độ phiếu đó sao rồi", entities)
    assert ids2 == ["Q0202-07-20261101-0002"]


def test_plan_route_deterministic_cases():
    p1 = intents.plan_route("cho xem vài báo cáo bất kỳ", [])
    assert p1 == [{"tool": "search_reports", "args": {"limit": 5}}]

    p2 = intents.plan_route("xem chi tiết phiếu Q0202-07-20261101-0002", [])
    assert p2 == [{"tool": "get_report_detail", "args": {"form_id": "Q0202-07-20261101-0002", "category": "Q0202-07"}}]

    p3 = intents.plan_route("bản tin sự cố hôm nay", [])
    assert p3 == [{"tool": "get_daily_digest", "args": {}}]

    p4 = intents.plan_route("báo cáo tồn đọng bị kẹt", [])
    assert p4 == [{"tool": "get_stuck_reports", "args": {}}]

    # Similar cases / 5 Whys stay with LLM
    assert intents.plan_route("gợi ý 5 whys cho lỗi hàn", []) is None
