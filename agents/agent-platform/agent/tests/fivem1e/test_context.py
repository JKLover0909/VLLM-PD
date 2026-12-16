from domain.fivem1e import context as cx
from domain.fivem1e.tools import lookup
from fivem1e_fakes import FakeClient

B_IDS = ["PCB_5M1E_20260106_0200", "PCB_5M1E_20260107_0400"]


def test_report_ids_from_list_outputs():
    assert cx.report_ids_from_output(lookup.list_reports(FakeClient(), rank="B")) == B_IDS
    assert cx.report_ids_from_output(lookup.search_reports(FakeClient(), keyword="")) == [
        "PCB_5M1E_20260107_0400",
        "PCB_5M1E_20260106_0300",
        "PCB_5M1E_20260106_0200",
        "PCB_5M1E_20251216_0119",
    ]


def test_report_ids_from_single_report_outputs():
    detail = lookup.get_report_detail(FakeClient(), "HB-C04-2512-01")
    assert cx.report_ids_from_output(detail) == ["PCB_5M1E_20251216_0119"]
    timeline = lookup.get_report_timeline(FakeClient(), "PCB_5M1E_20260106_0200")
    assert cx.report_ids_from_output(timeline) == ["PCB_5M1E_20260106_0200"]
    similar = lookup.find_similar_report(FakeClient(), "PCB_5M1E_20251216_0119")
    assert cx.report_ids_from_output(similar) == ["PCB_5M1E_20251216_0119"]


def test_report_ids_ignore_misses_counts_and_bad_input():
    miss = lookup.get_report_detail(FakeClient(), "PCB_5M1E_29990101_0001")
    assert cx.report_ids_from_output(miss) == []
    assert cx.report_ids_from_output(lookup.count_reports(FakeClient(), "rank")) == []
    assert cx.report_ids_from_output({"count": 0, "departments": []}) == []
    assert cx.report_ids_from_output("not a dict") == []
    many = {"reports": [{"report_id": f"PCB_5M1E_20260101_{i:04d}"} for i in range(30)]
            + [{"report_id": "PCB_5M1E_20260101_0000"}, {"report_id": ""}]}
    assert len(cx.report_ids_from_output(many)) == cx.MAX_ENTITIES


def test_resolve_ordinal_and_edge():
    assert cx.resolve_followup("Cái thứ 2 đang chờ bước nào?", B_IDS) == (B_IDS[1], False)
    assert cx.resolve_followup("Báo cáo thứ hai", B_IDS) == (B_IDS[1], False)
    assert cx.resolve_followup("Báo cáo đầu tiên có DRBFM không?", B_IDS) == (B_IDS[0], False)
    assert cx.resolve_followup("Báo cáo cuối cùng", B_IDS) == (B_IDS[1], False)


def test_resolve_asks_when_ambiguous_or_out_of_range():
    assert cx.resolve_followup("Cái thứ 9 đang chờ bước nào?", B_IDS) == (None, True)
    assert cx.resolve_followup("Cái thứ 2 đang chờ bước nào?", []) == (None, True)
    assert cx.resolve_followup("Báo cáo đó đang chờ bước nào?", B_IDS) == (None, True)
    assert cx.resolve_followup("Cái này có DRBFM không?", []) == (None, True)
    assert cx.resolve_followup("Báo cáo đó đang chờ bước nào?", [B_IDS[0]]) == (B_IDS[0], False)

def test_demonstrative_does_not_match_do_without_diacritic_meaning():
    # "do" (by/because) folds to the same text as "đó" (that); only the real "đó" may trigger.
    assert cx.resolve_followup("Báo cáo do ai duyệt?", B_IDS) == (None, False)
    assert cx.resolve_followup("Báo cáo do ai duyệt?", []) == (None, False)


def test_resolve_ignores_explicit_ids_and_plain_questions():
    for text in (
        "Chi tiết PCB_5M1E_20251216_0119",
        "Danh sách báo cáo hạng B",
        "Xin chào",
        "Báo cáo nào đang chờ bước thứ 3?",
        "Tìm báo cáo Hot press",
    ):
        assert cx.resolve_followup(text, B_IDS) == (None, False), text


def test_with_followup_hint():
    assert cx.with_followup_hint("Cái thứ 2?", B_IDS) == (
        "Cái thứ 2?\n[Hệ thống: báo cáo được nhắc tới = PCB_5M1E_20260107_0400]",
        False,
    )
    assert cx.with_followup_hint("Báo cáo đó?", B_IDS) == (
        "Báo cáo đó?\n[Hệ thống: không xác định được báo cáo người dùng nhắc tới. "
        "Hỏi lại người dùng muốn xem báo cáo nào (một trong: PCB_5M1E_20260106_0200, "
        "PCB_5M1E_20260107_0400); không gọi tool, không đoán mã.]",
        True,
    )
    assert cx.with_followup_hint("Xin chào", B_IDS) == ("Xin chào", False)
