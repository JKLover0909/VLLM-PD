import pytest
from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e import guards
from domain.fivem1e.service import Fivem1eService
from domain.fivem1e.text import fold
from fivem1e_fakes import FakeClient, ScriptedLLM


@pytest.mark.parametrize("answer", [
    "Chưa có thông tin về tên bước 5.",
    "Chưa có thông tin về tên bước số 12",
    "Chưa có thông tin.",
])
def test_no_info_reply_passes_after_nudge(answer):
    assert guards.guard_action("Tên bước 5 là gì?", answer, tools_ran=False, retried=True) == "pass"


@pytest.mark.parametrize("answer", [
    "Chưa có thông tin, nhưng có 3 báo cáo đang chờ.",
    "Chưa có thông tin về bước 5 của PCB_5M1E_20260106_0200.",
    "Chưa có thông tin.\n| A | 12 |",
    "Có 3 báo cáo. Chưa có thông tin về tên bước 5.",
    "Chưa có thông tin về bước 5 nhưng bước 16 đang chờ nhiều nhất.",
    "Chưa có thông tin. Vui lòng cung cấp mã báo cáo.",
    "Chưa có thông tin về báo cáo, vui lòng cung cấp mã báo cáo",
])
def test_no_info_with_data_still_falls_back(answer):
    assert guards.guard_action("Tên bước 5 là gì?", answer, tools_ran=False, retried=True) == "fallback"


def test_no_info_reply_is_still_nudged_once():
    assert guards.guard_action(
        "Tên bước 5 là gì?", "Chưa có thông tin về tên bước 5.", tools_ran=False, retried=False,
    ) == "nudge"


def test_step_name_turn_keeps_no_info_answer():
    llm = ScriptedLLM([
        {"content": "Chưa có thông tin về tên bước 5.", "tool_calls": []},
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    out = svc.ask(FakeClient(), "u:noinfo", "Bước 5 tên là gì?")

    assert len(llm.calls) == 2
    assert out["answer"] == "Chưa có thông tin về tên bước 5."
    assert guards.no_info_reply(fold(out["answer"]))
