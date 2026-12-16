"""Unit tests for info request tool-call fallback (H31 / Qwen3.5-9B invented data fix)."""
import json
import pytest

from conftest import MID, _tables
from fakes import FakeClient
from test_service import _answer, _service

from domain.msm.guards import info_request_tcs


def test_info_request_tcs_returns_tool_call_for_single_machine():
    tcs = info_request_tcs("Thông tin máy May11", ["May11"])
    assert len(tcs) == 1
    tc = tcs[0]
    assert tc["id"] == "call_get_machine_detail_fallback"
    assert tc["type"] == "function"
    assert tc["function"]["name"] == "get_machine_detail"
    args = json.loads(tc["function"]["arguments"])
    assert args == {"machine_id": "May11"}


def test_info_request_tcs_returns_empty_when_two_machines_linked():
    assert info_request_tcs("Thông tin máy May11 và May12", ["May11", "May12"]) == []


def test_info_request_tcs_returns_empty_for_no_machines():
    assert info_request_tcs("Thông tin máy", []) == []


@pytest.mark.parametrize("text", [
    "đăng xuất máy May11",
    "sửa máy May11",
    "thêm máy May11",
    "xóa máy May11",
    "hiệu chuẩn máy May11",
    "phán định máy May11",
])
def test_info_request_tcs_returns_empty_for_write_or_action_intents(text):
    assert info_request_tcs(text, ["May11"]) == []


@pytest.mark.parametrize("engine", ["graph", "legacy"])
def test_info_fallback_when_llm_fabricates_data_and_ignores_nudge(tmp_path, engine):
    fabricated = (
        "Tôi đã nhận được thông tin về máy **May11**.\n\n"
        "*   **Mã máy:** May11\n*   **Trạng thái:** Active\n"
        "*   **Hạn hiệu chuẩn hiện tại:** 2027-06-03\n"
    )
    ignoring_nudge = "Bạn muốn làm gì? Tôi chưa gọi tool nào."
    final_answer = "Máy May11 đang hoạt động bình thường."

    script = [
        _answer(fabricated),
        _answer(ignoring_nudge),
        _answer(final_answer),
    ]

    svc = _service(tmp_path, script, engine=engine)
    client = FakeClient(_tables(), username="admin")
    out = svc.ask(client, f"admin:h31-{engine}", "Thông tin máy AGENT-T01")

    called_tools = [c["tool"] for c in out["tool_calls"]]
    assert "get_machine_detail" in called_tools
    assert any(c.get("args") == {"machine_id": MID} for c in out["tool_calls"])
    assert out["answer"] == final_answer
