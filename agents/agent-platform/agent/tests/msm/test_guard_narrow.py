import json
import sys
from pathlib import Path

import pytest

from domain.msm.guards import fake_action, needs_tool, should_nudge

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval" / "msm" / "load"))


@pytest.mark.parametrize("text", ["máy nào sắp hết hạn", "hạn hiệu chuẩn của May11", "ai phụ trách May11",
                                  "danh sách máy quá hạn", "kế hoạch tháng 11"])
def test_still_forces_tool(text):
    assert needs_tool(text, "")


@pytest.mark.parametrize("text", ["xin chào", "cảm ơn bạn", "bạn là ai vậy", "hai người kia"])
def test_no_longer_forces_tool(text):
    assert not needs_tool(text, "")


def test_identity_answer_is_not_a_fake_action():
    # 19/11: "bạn là ai" — câu giới thiệu năng lực có chữ "Xác nhận" bị coi là bịa thao tác,
    # chạy lại rồi trả FAKE_FALLBACK_GENERIC thay cho câu giới thiệu.
    answer = ("Tôi trợ lý vận hành hệ thống MSM. Việc tôi làm: tra cứu thiết bị quá hạn, "
              "kế hoạch hiệu chuẩn, soạn thao tác ghi (bạn bấm Xác nhận mới thực hiện).")
    out = {"answer": answer, "tool_calls": [], "pending_ids": []}
    assert fake_action("bạn là ai", out) is False
    assert should_nudge("bạn là ai", answer, []) is False


def test_guard_detects_person_negative_hallucination():
    # Model bịa "không tìm thấy nhân viên" mà chưa gọi find_person -> phải ép gọi tool.
    out = {"answer": "Không tìm thấy nhân viên Nguyễn Thị Thanh Thôi", "tool_calls": [], "pending_ids": []}
    assert fake_action("nguyễn thị thanh thôi", out) is True
    assert should_nudge("nguyễn thị thanh thôi", out["answer"], []) is True


def test_guard_forces_tool_on_arbitrary_machine_requests():
    # Khi người dùng nói "máy nào cũng được" mà model trả lời đòi mã máy -> phải nudge ép gọi tool.
    answer = "Để tra cứu thông tin của một máy bất kỳ, tôi cần mã máy (machine_id). Bạn vui lòng cung cấp mã máy."
    assert should_nudge("máy nào cũng được", answer, []) is True
    assert should_nudge("tra cứu cho tôi thông tin của một máy bất kỳ", answer, []) is True


def test_guard_rate_counts(tmp_path):
    import guard_rate
    p = tmp_path / "t.jsonl"
    rows = [{"event": "llm"}, {"event": "llm"}, {"event": "guard.force_tool"},
            {"event": "guard.fake_action"}, {"event": "tool.call"}]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n", encoding="utf-8")
    assert guard_rate.count(p) == {"llm": 2, "force_tool": 1, "fake_action": 1, "claim_fixed": 0}
