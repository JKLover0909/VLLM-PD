import pytest
from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e import guards
from domain.fivem1e.service import Fivem1eService
from fivem1e_fakes import FakeClient, ScriptedLLM, tool_call


@pytest.mark.parametrize("text", [
    "Tháng này trời đẹp quá",
    "Đêm nay bạn làm gì",
    "Cho tôi xem bản demo",
    "Hàng ngày bạn làm gì",
    "Chúc mừng thăng chức",
])
def test_chat_is_not_a_data_question(text):
    assert not guards.needs_data(text)


@pytest.mark.parametrize("text", [
    "Đếm báo cáo theo hạng",
    "Đếm theo hạng",
    "Hạng A có mấy cái",
    "dem theo hang",
    "cho tôi dem theo hang",
    "Khách hàng nào được báo",
    "tim bao cao hot press",
    "Bước 5 có gì",
    "PCB_5M1E_20251216_0119",
])
def test_data_questions_still_match(text):
    assert guards.needs_data(text)


def test_chat_turn_after_scoped_turn_gets_no_scope_hint():
    llm = ScriptedLLM([
        {"content": "", "tool_calls": [tool_call("list_reports", {"rank": "B"})]},
        {"content": "Có 2 báo cáo.", "tool_calls": []},
        {"content": "Vâng, trời đẹp.", "tool_calls": []},
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    svc.ask(FakeClient(), "u:chat", "Cho xem báo cáo")
    svc.ask(FakeClient(), "u:chat", "Tháng này trời đẹp quá")
    assert llm.calls[-1]["messages"][-1] == {"role": "user", "content": "Tháng này trời đẹp quá"}
