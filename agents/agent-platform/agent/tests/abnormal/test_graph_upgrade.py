"""Test nâng cấp graph đa lượt: Ctx, guard node, định tuyến tất định và streaming."""
from langgraph.checkpoint.memory import MemorySaver

from domain.abnormal.graph.build import build_graph
from domain.abnormal.graph.state import Ctx


class _SeqLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.seen_messages = []

    def chat(self, messages, tools=None):
        self.seen_messages.append(messages)
        return self.responses.pop(0)


class _StubClient:
    def list_reports(self, abnormal="AB_PRODUCT_MKHC", condition=None, limit=16, offset=0):
        return [{"Form_Id": "Q0202-06-20261101-0001", "Lot_Id": "L1", "Product_Id": "P1", "Progress": "50%"}]

    def count_reports(self, abnormal="AB_PRODUCT_MKHC", condition=None):
        return 1

    def get_form(self, form_id, category="Q0202-06", user_id=None):
        return {"Form_Id": form_id, "Form_Data": {}}


def test_graph_resets_per_turn_fields_keeps_entities():
    llm = _SeqLLM([
        {"content": "Danh sách đây.", "tool_calls": []},
        {"content": "Chi tiết đây.", "tool_calls": []},
    ])
    g = build_graph(client=_StubClient(), llm=llm, checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "u:t1"}}

    r1 = g.invoke(
        {"messages": [{"role": "user", "content": "xem báo cáo bất kỳ"}]},
        config=cfg,
        context=Ctx(message_id="m1"),
    )
    assert "Q0202-06-20261101-0001" in (r1.get("entities") or [])

    r2 = g.invoke(
        {"messages": [{"role": "user", "content": "xem chi tiết phiếu đó"}]},
        config=cfg,
        context=Ctx(message_id="m2"),
    )
    assert r2["answer"] == "Chi tiết đây."
    assert any(tc["tool"] == "get_report_detail" for tc in r2["executed_tools"])
    # Single system message at index 0
    assert sum(1 for m in llm.seen_messages[-1] if m.get("role") == "system") == 1
