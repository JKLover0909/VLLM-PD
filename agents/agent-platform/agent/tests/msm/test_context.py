"""006 S1: context.py — hydration, co-reference, action turn (design v3 Q-B..Q-L)."""
import pytest

from domain.msm import context as cx
from domain.msm import guards
from domain.msm.tools import views

A, B, C = "completeOverdueTest", "MSAP Model", "May11"


def _plan_out(ids):
    rows = [{"machineId": i, "machineName": "x", "departmentName": "D", "pic": "p", "due": "2026-11-30"} for i in ids]
    return {"_view": views.table_view("plan", rows, len(rows), "Kế hoạch")}


def test_entities_from_plan_table_view(tmp_path, monkeypatch):
    from domain.msm import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    assert cx.entities_from_output("get_calibration_plan", _plan_out([A, B])) == [A, B]


def test_entities_from_output_ignores_non_list_tools_and_people(tmp_path, monkeypatch):
    from domain.msm import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    assert cx.entities_from_output("get_machine_detail", _plan_out([A])) == []
    people = {"_view": views.table_view("people", [{"userName": "u"}], 1, "Nhân viên")}
    assert cx.entities_from_output("search_machines", people) == []
    assert cx.entities_from_output("search_machines", {"error": "API"}) == []
    assert cx.entities_from_output("search_machines", None) == []


def test_merge_entities_cap_6():
    out = cx.merge_entities(["a", "b", "c", "d", "e", "f"], ["x", "b"])
    assert out == ["x", "b", "a", "c", "d", "e"]


def _list_call(ids):
    return {"tool": "get_calibration_plan", "args": {"month": "2026-11"}, "error": None, "entities": ids}


def test_after_turn_cap_holds_after_20_turns():
    ents, active, age = [], [], 0
    for i in range(20):
        ids = [f"M{i}-{j}" for j in range(5)]
        ents, active, age = cx.after_turn(ents, active, age, [_list_call(ids)], False)
        assert len(ents) <= cx.ENTITY_CAP and len(active) <= cx.ACTIVE_CAP
    assert active == [f"M19-{j}" for j in range(5)] and age == 0


def test_after_turn_last_list_replaces_active_set():
    ents, active, age = cx.after_turn([], [A, B, C], 2, [_list_call([C]), _list_call([A, B])], False)
    assert active == [A, B] and age == 0


def test_after_turn_skips_clarify_and_errors():
    calls = [{"tool": "get_machine_detail", "args": {"machine_id": "X1"}, "error": "NOT_FOUND"},
             {"tool": "get_machine_detail", "args": {"machine_id": "X2"}, "error": None, "clarify": {"options": []}},
             {"tool": "get_machine_detail", "args": {"machine_id": "X3"}, "error": None}]
    ents, _, _ = cx.after_turn([], [], 0, calls, False)
    assert ents == ["X3"]


def test_after_turn_active_set_expires_after_ttl():
    active, age = [A, B], 0
    for _ in range(cx.ACTIVE_TTL):
        _, active, age = cx.after_turn([], active, age, [], False)
        assert active == [A, B]
    _, active, age = cx.after_turn([], active, age, [], False)
    assert active == [] and age == 0


def test_after_turn_used_active_resets_age():
    _, active, age = cx.after_turn([], [A, B], 3, [], True)
    assert active == [A, B] and age == 0


@pytest.mark.parametrize("text", ["2 máy đấy", "2 máy đó", "hai máy ấy", "2 máy này", "2 máy trên",
                                  "cả 2 luôn cập nhật hết đầy đủ", "cả hai", "cả hai máy", "2 thiết bị đó",
                                  "2 máy đấy ai quản lý", "Cả 2 nhé"])
def test_coref_count_resolves(text):
    r = cx.resolve_turn(text, [], [C], [A, B])
    assert r.ids == (A, B) and r.marker == "count" and r.derived and not r.unresolved


@pytest.mark.parametrize("text", ["các máy đó", "các máy trên", "những thiết bị đấy", "cả mấy máy"])
def test_coref_all_resolves(text):
    r = cx.resolve_turn(text, [], [], [A, B, C])
    assert r.ids == (A, B, C) and r.marker == "all"


def test_coref_count_mismatch_asks():
    r = cx.resolve_turn("cả 2 sửa luôn", [], [], [A, B, C])
    assert r.unresolved and r.ids == ()
    assert r.ask == f"Bạn muốn chọn 2 máy nào trong 3 máy: {A}, {B} hay {C}?"


@pytest.mark.parametrize("text", ["tất cả bộ phận", "các máy nào đang quá hạn", "máy đo nhiệt độ",
                                  "cả 2 bộ phận", "cả năm nay", "ca 2 có ai", "nó là gì"])
def test_coref_no_marker(text):
    r = cx.resolve_turn(text, [], [A, B], [A, B])
    assert r.marker is None and r.ids == () and not r.unresolved


def test_coref_count_ignores_stale_entities():
    r = cx.resolve_turn("cả 2 máy đó", [], [A, B], [])
    assert r.ids == () and not r.unresolved and r.marker is None
    r2 = cx.resolve_turn("cả 2 máy đó sửa luôn", [], [A, B], [])
    assert r2.unresolved and r2.ask == cx.ASK_WHICH


def test_coref_overlap_count_before_single():
    assert cx.resolve_turn("2 máy đấy", [], [], [A, B]).marker == "count"


def test_coref_single_prefers_screen():
    assert cx.resolve_turn("máy đó", [], [C, A], [A, B], screen_id=B).ids == (B,)
    assert cx.resolve_turn("máy này", [], [C, A], [A, B]).ids == (C,)


def test_coref_single_empty_unresolved():
    r = cx.resolve_turn("sửa máy đó đi", [], [], [])
    assert r.unresolved and r.ask == cx.ASK_WHICH


def test_pronoun_only_with_one_candidate():
    assert cx.resolve_turn("nó hết hạn chưa", [], [A], []).ids == (A,)
    assert cx.resolve_turn("nó hết hạn chưa", [], [], []).marker is None


def test_linked_overrides_marker():
    r = cx.resolve_turn("cả 2 máy đó và AGENT-T01", ["AGENT-T01"], [], [A, B])
    assert r.ids == ("AGENT-T01",) and not r.derived and r.marker is None


def test_action_fallback_two_active_asks_and_sets_pending_intent():
    r = cx.resolve_turn("thêm người hiệu chuẩn là tôi nhé", [], [A, B], [A, B])
    assert r.unresolved and r.marker == "fallback"
    assert r.ask == f'Bạn muốn thực hiện cho máy nào: {A} hay {B}? Nói "cả 2" nếu áp dụng cho tất cả.'
    assert r.new_pending_intent == "thêm người hiệu chuẩn là tôi nhé"


def test_action_fallback_one_active_resolves():
    r = cx.resolve_turn("cập nhật PIC là tôi", [], [], [A])
    assert r.ids == (A,) and r.derived and r.marker == "fallback"


def test_action_fallback_skips_create_intent():
    assert cx.resolve_turn("thêm máy mới", [], [], [A, B]).marker is None


def test_pending_intent_carried_to_marker_turn():
    r = cx.resolve_turn("2 máy đấy luôn", [], [A, B], [A, B], pending_intent="thêm người hiệu chuẩn là tôi nhé")
    assert r.ids == (A, B) and r.carried_intent == "thêm người hiệu chuẩn là tôi nhé" and r.is_action
    assert cx.turn_targets(r, "2 máy đấy luôn") == [A, B]
    hint = cx.context_hint(r)
    assert hint == f'[Hệ thống: "2 máy đấy" = các máy {A}, {B} — yêu cầu trước: "thêm người hiệu chuẩn là tôi nhé"]'


@pytest.mark.parametrize("text,expected", [
    ("cả 2 luôn cập nhật hết đầy đủ", True), ("thêm người hiệu chuẩn là tôi nhé", True),
    ("nhập kết quả cho cả 2", True), ("ok làm ngay", True),
    ("cập nhật thông tin hiệu chuẩn như thế nào", False), ("2 máy đấy gần đây thế nào", False),
    ("đội bảo trì của 2 máy đấy", False), ("máy đạt chưa", False), ("sửa ở đâu?", False),
    ("2 máy đấy ai quản lý", False)])
def test_is_action_turn_table(text, expected):
    assert cx.is_action_turn(text) is expected


def test_turn_targets_only_on_action_turns():
    r = cx.resolve_turn("2 máy đấy ai quản lý", [], [], [A, B])
    assert r.ids == (A, B) and cx.turn_targets(r, "2 máy đấy ai quản lý") == []
    r2 = cx.resolve_turn("cả 2 luôn cập nhật hết đầy đủ", [], [], [A, B])
    assert cx.turn_targets(r2, "cả 2 luôn cập nhật hết đầy đủ") == [A, B]
    r3 = cx.resolve_turn("sửa AGENT-T01", ["AGENT-T01"], [], [])
    assert cx.turn_targets(r3, "sửa AGENT-T01") == []


def test_context_hint_has_no_guard_words():
    r = cx.Resolution(ids=("X", "Y"), marker="count", marker_text="", derived=True)
    words = (guards.ACTION_WORDS + guards.CREATE_WORDS + guards.FOLLOWUP_WORDS + guards.HOWTO_MARKERS
             + guards.DOC_QUESTION_MARKERS)
    for hint in (cx.context_hint(r), cx.context_hint(cx.Resolution(ids=("X", "Y"), marker="count",
                                                                    marker_text="", derived=True,
                                                                    carried_intent="Z"))):
        assert hint and not any(w in hint.lower() for w in words), hint
    assert cx.context_hint(cx.Resolution(ids=("X",), derived=False)) == ""


def test_compose_partial_lists_failed_and_unattempted():
    calls = [{"tool": "propose_change_status", "args": {"machine_id": A}, "error": None},
             {"tool": "propose_change_status", "args": {"machine_id": B}, "error": "VALIDATION"}]
    out = cx.compose_partial("Đã soạn.", [A, B, C], calls)
    assert out == ("Đã soạn.\n\nChưa soạn được cho máy " + B + ": thiếu hoặc sai thông tin\n"
                   "Chưa soạn thao tác cho máy " + C + ".")
    assert cx.compose_partial("Đã soạn.", [A], [{"tool": "search_docs", "args": {}, "error": None}]) == "Đã soạn."
    assert cx.compose_partial("Đã soạn.", [], calls) == "Đã soạn."


def test_read_turn_count_mismatch_answers_all():
    r = cx.resolve_turn("2 máy đấy ai quản lý", [], [], [A, B, C])
    assert r.ids == (A, B, C) and r.derived and not r.unresolved and r.marker == "count"
    assert cx.turn_targets(r, "2 máy đấy ai quản lý") == []


def test_read_turn_single_without_candidate_no_ask():
    r = cx.resolve_turn("máy đó hết hạn chưa", [], [], [])
    assert not r.unresolved and r.ids == () and r.marker is None


def test_action_count_mismatch_asks_and_keeps_intent():
    r = cx.resolve_turn("2 máy đấy luôn", [], [], [A, B, C], pending_intent="thêm người hiệu chuẩn là tôi nhé")
    assert r.unresolved and r.ask == f"Bạn muốn chọn 2 máy nào trong 3 máy: {A}, {B} hay {C}?"
    assert r.new_pending_intent == "thêm người hiệu chuẩn là tôi nhé"


def test_fallback_keeps_existing_pending_intent():
    r = cx.resolve_turn("ok làm ngay", [], [], [A, B, C], pending_intent="P")
    assert r.unresolved and r.new_pending_intent == "P"


def test_intent_carried_on_action_text():
    r = cx.resolve_turn("cả 3 luôn làm ngay", [], [], [A, B, C], pending_intent="P")
    assert r.ids == (A, B, C) and r.carried_intent == "P"
    assert cx.turn_targets(r, "cả 3 luôn làm ngay") == [A, B, C]


def test_resolve_turn_ordinal():
    active = ["DEV-01", "DEV-02", "DEV-03"]
    # Single ordinal
    r = cx.resolve_turn("con thứ 2", [], [], active)
    assert r.marker == "ordinal" and r.ids == ("DEV-02",) and not r.unresolved

    # Multi ordinal
    r2 = cx.resolve_turn("máy 1 và 3", [], [], active)
    assert r2.marker == "ordinal" and r2.ids == ("DEV-01", "DEV-03")

    # Slice ordinal
    r3 = cx.resolve_turn("2 máy đầu", [], [], active)
    assert r3.marker == "ordinal" and r3.ids == ("DEV-01", "DEV-02")

    # Out of range
    r4 = cx.resolve_turn("máy thứ 5", [], [], active)
    assert r4.unresolved is True
    assert "chọn số thứ tự nằm ngoài danh sách" in r4.ask

    # Carried action intent
    r5 = cx.resolve_turn("con thứ 2 luôn", [], [], active, pending_intent="cập nhật PIC là tôi")
    assert r5.ids == ("DEV-02",)
    assert r5.carried_intent == "cập nhật PIC là tôi"


def test_capture_action_turn_no_target():
    from domain.msm.context import resolve_turn
    r = resolve_turn("đổi tên máy KhanhBeo thành Tiendeptrai", [], [], [])
    assert r.new_pending_intent == "đổi tên máy KhanhBeo thành Tiendeptrai"
    assert r.marker is None and r.unresolved is False


def test_capture_excludes_create_and_cert():
    from domain.msm.context import resolve_turn
    r1 = resolve_turn("thêm máy mới tên X", [], [], [])
    assert r1.new_pending_intent == ""
    # cert-write text
    r2 = resolve_turn("nhập hiệu chuẩn theo chứng chỉ cho máy X", [], [], [])
    assert r2.new_pending_intent == ""


def test_apply_on_correction_turn():
    from domain.msm.context import resolve_turn, context_hint, turn_targets
    P = "đổi tên máy KhanhBeo thành Tiendeptrai"
    r = resolve_turn("nhầm, là máy MAYcuaTien", ["MAYcuaTien"], [], [], pending_intent=P)
    assert r.apply_intent is True
    assert r.carried_intent == P
    h = context_hint(r)
    assert "yêu cầu trước" in h and "Gọi propose_*" in h
    assert turn_targets(r, "nhầm, là máy MAYcuaTien") == ["MAYcuaTien"]


def test_apply_unset_on_read_turn():
    from domain.msm.context import resolve_turn
    P = "đổi tên máy KhanhBeo thành Tiendeptrai"
    r = resolve_turn("xem chi tiết máy MAYcuaTien", ["MAYcuaTien"], [], [], pending_intent=P)
    assert r.apply_intent is False


def test_apply_single_machine_only():
    from domain.msm.context import resolve_turn
    P = "đổi tên máy A thành B"
    r = resolve_turn("nhầm, là máy X và Y", ["X", "Y"], [], [], pending_intent=P)
    assert r.apply_intent is False




_INTENT = "đổi tên máy KhanhBeo thành X"


@pytest.mark.parametrize("text", [
    "cho tôi xem máy làm việc May11",
    "máy May11 là máy gì",
    "thiết bị May11 nhầm trạng thái rồi?",
])
def test_review015_read_turn_does_not_apply_carried_intent(text):
    res = cx.resolve_turn(text, ["May11"], ["May11"], [], None, _INTENT)
    assert res.apply_intent is False and res.carried_intent == ""


def test_review015_bare_la_may_at_start_is_correction():
    res = cx.resolve_turn("là máy May11", ["May11"], ["May11"], [], None, _INTENT)
    assert res.apply_intent is True


def test_review015_correction_still_applies():
    res = cx.resolve_turn("nhầm, là máy May11", ["May11"], ["May11"], [], None, _INTENT)
    assert res.apply_intent is True and res.carried_intent == _INTENT


def test_extract_screen_machine():
    assert guards.extract_screen_machine("[Màn hình hiện tại: msm-machine — máy đang mở: May11]\nlô") == "May11"
    assert guards.extract_screen_machine("[Màn hình hiện tại: ? — máy đang mở: AGENT-T01]\nxem") == "AGENT-T01"
    assert guards.extract_screen_machine("[Màn hình hiện tại: msm-machine]\nlô") is None
    assert guards.extract_screen_machine("xem máy May11") is None
    assert guards.extract_screen_machine("") is None


def test_has_coreference_marker_filters_greetings_and_matches_deictics():
    assert guards.has_coreference_marker("lô") is False
    assert guards.has_coreference_marker("[Màn hình hiện tại: msm-machine]\nlô") is False
    assert guards.has_coreference_marker("bạn có thể làm gì") is False
    assert guards.has_coreference_marker("thông tin máy đó") is True
    assert guards.has_coreference_marker("con này hạn bao giờ") is True
    assert guards.has_coreference_marker("máy trên ai phụ trách") is True
    assert guards.has_coreference_marker("sửa nó sang Broken") is True
    assert guards.has_coreference_marker("cập nhật cả 2 máy đó") is True


def test_context_user_msg_gated_by_coreference_or_allow_context():
    msg_greet = guards.context_user_msg("[Màn hình hiện tại: msm-machine]\nlô", [], ["May11"])
    assert "máy đang được nói tới gần nhất" not in msg_greet

    msg_deictic = guards.context_user_msg("xem máy đó", [], ["May11"])
    assert "máy đang được nói tới gần nhất là May11" in msg_deictic

    msg_allowed = guards.context_user_msg("đổi sang Broken", [], ["May11"], allow_context=True)
    assert "máy đang được nói tới gần nhất là May11" in msg_allowed


def test_advance_entities_clears_after_entity_ttl():
    ents, age = ["May11"], 0
    for _ in range(cx.ENTITY_TTL):
        ents, age = cx.advance_entities(ents, age, [])
        assert ents == ["May11"]
    ents, age = cx.advance_entities(ents, age, [])
    assert ents == [] and age == 0


def test_advance_entities_resets_on_mention_and_skips_error_clarify():
    ents, age = cx.advance_entities(["May11"], 2, [
        {"tool": "get_machine_detail", "args": {"machine_id": "X1"}, "error": "NOT_FOUND"},
        {"tool": "get_machine_detail", "args": {"machine_id": "X2"}, "error": None, "clarify": {"options": ["A"]}},
    ])
    assert ents == ["May11"] and age == 3

    ents, age = cx.advance_entities(["May11"], 3, [
        {"tool": "get_machine_detail", "args": {"machine_id": "CAL-01"}, "error": None},
    ])
    assert ents == ["CAL-01", "May11"] and age == 0

