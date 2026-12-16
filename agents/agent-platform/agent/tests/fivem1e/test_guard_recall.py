from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e.service import Fivem1eService
from fivem1e_fakes import FakeClient, ScriptedLLM, tool_call


KNOWN_ID = "PCB_5M1E_20251216_0119"
RECALL_ANSWER = f"Câu đầu tiên bạn hỏi về báo cáo {KNOWN_ID}, đang chờ bước 16."


def test_recall_of_listed_report_passes_guard():
    llm = ScriptedLLM([
        {"content": "", "tool_calls": [tool_call("get_report_detail", {"report_id": KNOWN_ID})]},
        {"content": "Báo cáo PCB_5M1E_20251216_0119 đang chờ bước 16.", "tool_calls": []},
        {"content": RECALL_ANSWER, "tool_calls": []},
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    client = FakeClient()

    svc.ask(client, "u:recall", f"Cho tôi xem báo cáo {KNOWN_ID}")
    out = svc.ask(client, "u:recall", "Ở câu đầu tiên tôi hỏi về báo cáo nào?")

    assert out["answer"] == RECALL_ANSWER
    assert out["tool_calls"] == []


def test_invented_detail_for_id_typed_in_question_still_forces_tool():
    invented = f"Báo cáo {KNOWN_ID} đang chờ bước 3, hạng C."
    llm = ScriptedLLM([
        {"content": invented, "tool_calls": []},
        {"content": "", "tool_calls": [tool_call("get_report_detail", {"report_id": KNOWN_ID})]},
        {"content": f"Báo cáo {KNOWN_ID} đang chờ bước 16.", "tool_calls": []},
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    out = svc.ask(FakeClient(), "u:forced", f"Cho tôi chi tiết báo cáo {KNOWN_ID}")

    assert any(c["tool"] == "get_report_detail" for c in out["tool_calls"])
    assert out["answer"] == f"Báo cáo {KNOWN_ID} đang chờ bước 16."
