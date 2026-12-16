from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e import guards
from domain.fivem1e.guards import FALLBACK_NO_DATA
from domain.fivem1e.service import Fivem1eService
from fivem1e_fakes import FakeClient, ScriptedLLM, tool_call

B_IDS = frozenset({"PCB_5M1E_20260106_0200", "PCB_5M1E_20260107_0400"})


def test_followup_ask_still_rejects_unknown_ids_and_counts():
    ga = guards.guard_action
    ask = "Bạn muốn xem báo cáo PCB_5M1E_20260106_0200 hay PCB_5M1E_20260107_0400?"
    assert ga("Báo cáo đó thế nào?", ask, tools_ran=False, retried=False,
              followup_ask=True, known_ids=B_IDS) == "pass"
    assert ga("Báo cáo đó thế nào?", "Bạn muốn xem báo cáo nào?", tools_ran=False,
              retried=False, followup_ask=True) == "pass"
    assert ga("Báo cáo đó thế nào?",
              "Có 2 báo cáo phù hợp: PCB_5M1E_20260106_0200 hay PCB_5M1E_20260107_0400?",
              tools_ran=False, retried=False, followup_ask=True, known_ids=B_IDS) == "pass"
    assert ga("Báo cáo đó thế nào?", "| Hạng | Số |\n|---|---|\n| A | 7 |", tools_ran=False,
              retried=False, followup_ask=True, known_ids=B_IDS) == "fallback"
    assert ga("Báo cáo đó thế nào?", "Báo cáo PCB_5M1E_20991231_9999 đang chờ bước 3.",
              tools_ran=False, retried=False, followup_ask=True, known_ids=B_IDS) == "fallback"
    assert ga("Báo cáo đó thế nào?", "Tổng số báo cáo: 12.", tools_ran=False,
              retried=False, followup_ask=True, known_ids=B_IDS) == "fallback"


def test_ask_turn_with_invented_id_falls_back():
    llm = ScriptedLLM([
        {"content": "", "tool_calls": [tool_call("list_reports", {"rank": "B"})]},
        {"content": "Có 2 báo cáo.", "tool_calls": []},
        {"content": "Báo cáo PCB_5M1E_20991231_9999 đang chờ bước 3.", "tool_calls": []},
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    svc.ask(FakeClient(), "u:askfab", "Cho xem báo cáo")
    out = svc.ask(FakeClient(), "u:askfab", "Báo cáo đó thế nào?")
    assert out["answer"] == FALLBACK_NO_DATA
