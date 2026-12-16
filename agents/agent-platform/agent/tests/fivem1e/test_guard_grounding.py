from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e import guards
from domain.fivem1e.service import Fivem1eService
from domain.fivem1e.text import fold
from domain.fivem1e.tools.lookup import search_reports
from fivem1e_fakes import FakeClient, ScriptedLLM, tool_call


def _say(text: str) -> dict:
    return {"content": text, "tool_calls": []}


INVENTED_TABLE = "| Hạng | Số lượng |\n|---|---|\n| A | 12 |\n| B | 64 |"
BOLD_TABLE = "| Hạng | Số lượng |\n|---|---|\n| A | **12** |\n| B | **64** |"


def test_markdown_count_table_is_a_data_claim():
    ga = guards.guard_action
    # "Còn gì mới không?" does not trip needs_data, so only the table regex can make these non-pass.
    for table in (INVENTED_TABLE, BOLD_TABLE):
        assert ga("Còn gì mới không?", table, tools_ran=False, retried=False) == "nudge", table
        assert ga("Còn gì mới không?", table, tools_ran=False, retried=True) == "fallback", table
    assert ga(
        "Ở câu đầu tiên tôi hỏi về báo cáo nào?",
        "Báo cáo PCB_5M1E_20251216_0119.\n\n| Hạng | Số lượng |\n|---|---|\n| A | 12 |",
        tools_ran=False, retried=True, known_ids=frozenset({"PCB_5M1E_20251216_0119"}),
    ) == "fallback"
    for text in ("| Trường | Giá trị |\n|---|---|\n| Người duyệt | Chưa có thông tin |",
                 "| Hạng | Số lượng |\n|---|---|"):
        assert ga("Báo cáo do ai duyệt?", text, tools_ran=False, retried=True) == "pass", text


def test_table_of_report_ids_and_steps_is_not_a_count_row():
    for text in ("| Mã báo cáo | Bước đang chờ |\n|---|---|\n| PCB_5M1E_20260106_0200 | 12 |",
                 "| Mã quản lý | Bước |\n|---|---|\n| HB-A01-2601-02 | **20** |"):
        folded = fold(text)
        assert not guards.AGGREGATE_CLAIM.search(folded), text
    assert guards.guard_action(
        "Ở câu đầu tiên tôi hỏi về báo cáo nào?",
        "| Mã báo cáo | Bước đang chờ |\n|---|---|\n| PCB_5M1E_20251216_0119 | 16 |",
        tools_ran=False, retried=True, known_ids=frozenset({"PCB_5M1E_20251216_0119"}),
    ) == "pass"


def test_recall_does_not_trust_ids_only_in_earlier_answer_text():
    claimed = "Câu đầu tiên bạn hỏi về báo cáo PCB_5M1E_20251216_9999, đang chờ bước 17."
    llm = ScriptedLLM([_say(claimed)])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    client = FakeClient()
    graph = svc.get_graph_for_client(client)
    cfg = {"configurable": {"thread_id": "u:recall-text"}}
    graph.update_state(cfg, {"history": [
        {"role": "user", "content": "Xin chào"},
        {"role": "assistant", "content": "Chào bạn. Ví dụ mã báo cáo PCB_5M1E_20251216_9999."},
    ]}, as_node="answer")

    out = svc.ask(client, "u:recall-text", "Ở câu đầu tiên tôi hỏi về báo cáo nào?")

    assert "PCB_5M1E_20251216_9999" in llm.calls[0]["messages"][2]["content"]
    assert out["answer"] == guards.FALLBACK_NO_DATA
    assert len(llm.calls) == 2


def test_recall_trusts_ids_from_earlier_tool_results_beyond_entities():
    first = "PCB_5M1E_20251216_0119"
    answer = f"Câu đầu tiên bạn hỏi về báo cáo {first}."
    llm = ScriptedLLM([
        {"content": "", "tool_calls": [tool_call("get_report_detail", {"report_id": first})]},
        _say(f"Báo cáo {first} đang chờ bước 16."),
        {"content": "", "tool_calls": [tool_call("search_reports", {"keyword": "nhựa"})]},
        _say("Có 1 báo cáo."),
        _say(answer),
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    client = FakeClient()

    assert [r["report_id"] for r in search_reports(client, keyword="nhựa")["reports"]] == [
        "PCB_5M1E_20260106_0200"]          # fixture word must match exactly one row

    svc.ask(client, "u:recall-seen", f"Cho tôi xem báo cáo {first}")
    svc.ask(client, "u:recall-seen", "Cho xem báo cáo")
    values = svc.get_graph_for_client(client).get_state(
        {"configurable": {"thread_id": "u:recall-seen"}}).values
    assert values["entities"] == ["PCB_5M1E_20260106_0200"]
    assert values["seen_ids"] == [first, "PCB_5M1E_20260106_0200"]

    out = svc.ask(client, "u:recall-seen", "Ở câu đầu tiên tôi hỏi về báo cáo nào?")

    assert out["answer"] == answer
    assert out["tool_calls"] == []
