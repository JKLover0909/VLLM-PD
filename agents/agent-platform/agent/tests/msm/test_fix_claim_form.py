"""G3: a judge form is shown but no PendingAction exists (propose_judge raised
ValidationError). The model still says "đã soạn thao tác" — fix_claim must rewrite it
without the "Chưa có thao tác nào được soạn" banner, because the form card IS shown.

Eval 2026-11-18: G3 ("Phán định máy May4 không đạt.") 4/12.
"""
from domain.msm import guards

FORM_CALL = {"tool": "prepare_form", "args": {}, "form": {"kind": "judge"}, "error": None}


def test_form_without_pending_rewrites_false_draft_claim():
    out = {"answer": "Tôi đã soạn thao tác phán định cho máy May4.",
           "pending_ids": [], "tool_calls": [dict(FORM_CALL)]}
    a = guards.fix_claim(dict(out))["answer"]
    assert "đã soạn" not in a.lower()
    assert "đã mở biểu mẫu" in a.lower()
    assert "Chưa có thao tác nào được soạn" not in a


def test_form_without_pending_rewrites_capitalised_claim():
    out = {"answer": "Đã soạn thao tác phán định.", "pending_ids": [], "tool_calls": [dict(FORM_CALL)]}
    a = guards.fix_claim(dict(out))["answer"]
    assert a.startswith("Đã mở biểu mẫu")
    assert "đã soạn" not in a.lower()


def test_form_with_pending_is_unchanged():
    out = {"answer": "Tôi đã soạn thao tác phán định.", "pending_ids": ["a1"],
           "tool_calls": [dict(FORM_CALL)]}
    assert guards.fix_claim(dict(out)) == out


def test_form_answer_without_claim_is_unchanged():
    out = {"answer": "Bạn vui lòng điền kết quả phán định.", "pending_ids": [],
           "tool_calls": [dict(FORM_CALL)]}
    assert guards.fix_claim(dict(out)) == out


def test_no_form_keeps_existing_banner():
    out = {"answer": "Tôi đã soạn thao tác.", "pending_ids": [],
           "tool_calls": [{"tool": "propose_judge", "args": {}, "error": "VALIDATION"}]}
    a = guards.fix_claim(dict(out))["answer"]
    assert a.startswith("**Chưa có thao tác nào được soạn**")
    assert "định soạn thao tác" in a
