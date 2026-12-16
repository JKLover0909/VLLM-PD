import json

from conftest import MID
from domain.msm import actions
from domain.msm import guards


def test_agent_uses_shared_guards():
    from domain.msm import agent
    assert agent.needs_tool is guards.needs_tool and agent.CERT_WRITE is guards.CERT_WRITE
    assert agent.should_nudge is guards.should_nudge
    assert agent.Agent._fake_action("x", {"answer": "", "tool_calls": [], "pending_ids": []}) is False


ASK = ("Để thêm một thiết bị mới, tôi cần bạn cung cấp các thông tin sau:\n"
       "- **machine_id**: Mã máy (bắt buộc)\n- **machine_name**: Tên thiết bị")


def test_fake_action_allows_asking_for_required_fields():
    out = {"answer": ASK, "tool_calls": [], "pending_ids": []}
    assert guards.fake_action("thêm cho tôi một thiết bị mới", out) is False


def test_fake_action_still_flags_unconfirmed_claim():
    out = {"answer": "Tôi đã soạn thao tác, chờ người dùng xác nhận.", "tool_calls": [], "pending_ids": []}
    assert guards.fake_action("", out) is True


def test_fake_action_still_flags_lookup_without_tool():
    out = {"answer": "Không có máy nào.", "tool_calls": [], "pending_ids": []}
    assert guards.fake_action("Danh sách máy quá hạn", out) is True


def test_asks_for_info_ignores_claim():
    assert guards.asks_for_info(ASK) is True
    assert guards.asks_for_info(ASK + "\nTôi đã soạn thao tác.") is False


def test_fix_claim():
    out = {"answer": "Tôi đã soạn thao tác.", "pending_ids": [], "tool_calls": [{"tool": "propose_judge", "args": {}, "error": "VALIDATION"}]}
    a = guards.fix_claim(dict(out))["answer"]
    assert a.startswith("**Chưa có thao tác nào được soạn** (hệ thống báo VALIDATION)") and "định soạn thao tác" in a
    ok = {"answer": "Đã soạn", "pending_ids": ["a1"], "tool_calls": []}
    assert guards.fix_claim(dict(ok)) == ok

def test_form_turn_not_fake_action():
    out = {"answer": "Tôi đã soạn form, bạn điền rồi bấm Xem trước.", "pending_ids": [],
           "tool_calls": [{"tool": "prepare_form", "args": {}, "form": {"kind": "judge"}}]}
    assert guards.fake_action("phán định máy May4", out) is False
    assert guards.fix_claim(dict(out))["answer"] == out["answer"]


def test_pending_roundtrip_json(tb):
    pa = actions.plan_judge(tb.c, MID, "Y")
    pa.note_suffix = " | Đính kèm chứng chỉ: 1 file"
    d = actions.to_dict(pa); assert json.loads(json.dumps(d)) == d
    back = actions.from_dict(d)
    assert (back.id, back.kind, back.summary, actions.fingerprint(back)) == (pa.id, pa.kind, pa.summary, actions.fingerprint(pa))
    assert back.note_suffix == pa.note_suffix
    assert back.preview() == pa.preview()

G1_ASK = "Để nhập hiệu chuẩn cho máy May9, bạn vui lòng cung cấp các thông tin trên."

def test_should_nudge_when_machine_linked_even_if_asking():
    assert guards.should_nudge("Nhập hiệu chuẩn cho máy May9", G1_ASK, ["May9"]) is True

def test_should_nudge_create_without_machine():
    assert guards.should_nudge("thêm cho tôi một thiết bị mới", ASK, []) is True

def test_should_not_nudge_ask_without_machine():
    assert guards.should_nudge("cho tôi biết tình trạng", "Bạn vui lòng cung cấp thông tin sau: mã máy.", []) is False

def test_should_nudge_howto_question_even_if_answer_lists_fields():
    ans = "Khi phán định Không đạt, bạn cần nhập các thông tin sau: ngày hẹn."
    assert guards.should_nudge("Khi phán định Không đạt thì phải nhập gì?", ans, []) is True


def test_compact_strips_trailing_colon():
    raw = "Kế hoạch hiệu chuẩn tháng 12/2026 (tháng sau) gồm 4 máy:\n- M1\n- M2"
    assert guards.compact(raw) == "Kế hoạch hiệu chuẩn tháng 12/2026 (tháng sau) gồm 4 máy"


def test_should_nudge_followup_and_incomplete_answer():
    fab = "Kế hoạch hiệu chuẩn tháng 10/2026 (tháng trước) gồm 1 máy:"
    assert guards.should_nudge("tháng trước thì sao", fab, []) is True
    assert guards.should_nudge("tháng trước thì sao", "Chưa có dữ liệu.", []) is True
    assert guards.should_nudge("còn cái kia", "Danh sách gồm 2 thiết bị:", []) is True
    assert guards.should_nudge("còn cái kia", "Hiện có 3 máy cần kiểm tra.", []) is True
    assert guards.should_nudge("còn cái kia", "Hiện không có máy nào.", []) is True
    assert guards.should_nudge("cảm ơn bạn", "Không có gì ạ!", []) is False


def test_fake_action_does_not_trigger_on_followup_without_action_words():
    out = {"answer": "Tháng 10 không có lịch.", "tool_calls": [], "pending_ids": []}
    assert guards.fake_action("tháng trước thì sao", out) is False


FEEDBACK_8_ANS = (
    "Để trả lời chính xác về hạn hiệu chuẩn của các máy trong tháng này, tôi cần biết bạn đang hỏi về tháng nào (ví dụ: 11/2026).\n\n"
    "Bạn vui lòng cung cấp tháng cụ thể theo định dạng YYYY-MM (ví dụ: 2026-11) để tôi tra cứu kế hoạch hiệu chuẩn.\n\n"
    "Nếu bạn muốn xem tổng quan tình hình thiết bị đo hiện tại, tôi có thể cung cấp thông tin đó."
)


def test_feedback_8_should_nudge_on_lazy_time_refusal():
    assert guards.should_nudge("hạn hiệu chuẩn của các máy trong tháng này", FEEDBACK_8_ANS, []) is True


def test_feedback_8_fake_action_on_lazy_time_refusal():
    out = {"answer": FEEDBACK_8_ANS, "tool_calls": [], "pending_ids": []}
    assert guards.fake_action("hạn hiệu chuẩn của các máy trong tháng này", out) is True


def test_feedback_8_short_question_refusal_nudged():
    short_q = "Bạn muốn xem hạn hiệu chuẩn của tháng nào?"
    assert guards.should_nudge("hạn hiệu chuẩn của các máy trong tháng này", short_q, []) is True
    out = {"answer": short_q, "tool_calls": [], "pending_ids": []}
    assert guards.fake_action("hạn hiệu chuẩn của các máy trong tháng này", out) is True


def test_feedback_8_rephrased_refusal_nudged():
    rephrased = "Bạn vui lòng cung cấp tháng cần tra cứu (VD 2026-11) để tôi kiểm tra kế hoạch hiệu chuẩn."
    assert guards.should_nudge("hạn hiệu chuẩn của các máy trong tháng này", rephrased, []) is True
    out = {"answer": rephrased, "tool_calls": [], "pending_ids": []}
    assert guards.fake_action("hạn hiệu chuẩn của các máy trong tháng này", out) is True


def test_should_not_nudge_valid_clarification_on_temporal_query():
    assert guards.should_nudge("tháng này sửa máy giúp tôi", "Bạn muốn sửa máy nào?", []) is False
    assert guards.should_nudge("kế hoạch hiệu chuẩn", "Bạn muốn xem kế hoạch tháng nào?", []) is False



