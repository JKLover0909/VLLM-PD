import threading

from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e import config
from domain.fivem1e.context import SUMMARY_SYSTEM
from domain.fivem1e.graph import build_graph
from domain.fivem1e.service import Fivem1eService
from fivem1e_fakes import BlockingLLM, FakeClient, ScriptedLLM, tool_call


def _say(text: str) -> dict:
    return {"content": text, "tool_calls": []}


def test_prompt_contains_full_answers():
    long_answer = "Dòng 1.\n" + ("Nội dung trả lời dài cho kiểm tra lịch sử.\n" * 50)
    assert len(long_answer) > 1800
    llm = ScriptedLLM([_say(long_answer), _say("Tiếp.")])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    svc.ask(FakeClient(), "u:long", "Xin chào")
    svc.ask(FakeClient(), "u:long", "Tiếp tục")

    second = llm.calls[1]["messages"]
    assert second[2] == {"role": "assistant", "content": long_answer}


def test_old_thread_seeded_from_checkpoint_history():
    llm = ScriptedLLM([_say("Vẫn ổn."), _say("Lần ba.")])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    client = FakeClient()
    graph = svc.get_graph_for_client(client)
    cfg = {"configurable": {"thread_id": "u:old"}}
    legacy = [{"role": "user", "content": "Xin chào"}, {"role": "assistant", "content": "Chào bạn."}]
    graph.update_state(cfg, {"history": legacy}, as_node="answer")

    svc.ask(client, "u:old", "Bạn khỏe không")

    assert [m["content"] for m in llm.calls[0]["messages"][1:]] == [
        "Xin chào", "Chào bạn.", "Bạn khỏe không",
    ]
    assert [(r["role"], r["content"]) for r in svc._transcript.messages("u:old")] == [
        ("user", "Xin chào"), ("assistant", "Chào bạn."),
        ("user", "Bạn khỏe không"), ("assistant", "Vẫn ổn."),
    ]

    svc.ask(client, "u:old", "Còn gì nữa")

    assert [m["content"] for m in llm.calls[1]["messages"][1:]] == [
        "Xin chào", "Chào bạn.", "Bạn khỏe không", "Vẫn ổn.", "Còn gì nữa",
    ]
    assert graph.get_state(cfg).values["history"] == legacy


def test_injected_checkpointer_uses_private_memory_stores():
    first = Fivem1eService(llm=ScriptedLLM([_say("A.")]), checkpointer=MemorySaver())
    second = Fivem1eService(llm=ScriptedLLM([_say("B.")]), checkpointer=MemorySaver())

    first.ask(FakeClient(), "u:shared", "Xin chào")

    assert first._transcript.has_rows("u:shared")
    assert not second._transcript.has_rows("u:shared")


def test_stream_appends_transcript_once():
    svc = Fivem1eService(llm=ScriptedLLM([_say("Chào bạn.")]), checkpointer=MemorySaver())

    events = list(svc.ask_stream(FakeClient(), "u:st", "Xin chào"))

    assert [e["type"] for e in events][-2:] == ["answer", "done"]
    assert [(r["role"], r["content"]) for r in svc._transcript.messages("u:st")] == [
        ("user", "Xin chào"), ("assistant", "Chào bạn."),
    ]


def test_invoke_without_context_still_works():
    graph = build_graph(client=FakeClient(), llm=ScriptedLLM([_say("Chào.")]), checkpointer=MemorySaver())

    out = graph.invoke({"messages": [{"role": "user", "content": "Xin chào"}]},
                       config={"configurable": {"thread_id": "u:raw"}})

    assert out["answer"] == "Chào."


class SummaryAwareLLM(ScriptedLLM):
    """Answers summary calls itself; every other call goes to the script."""

    def __init__(self, responses: list[dict], fail_summary: bool = False):
        super().__init__(responses)
        self.summary_calls: list[dict] = []
        self.fail_summary = fail_summary

    def chat(self, messages, tools=None, tool_choice=None, **kwargs):
        if messages and messages[0].get("content") == SUMMARY_SYSTEM:
            self.summary_calls.append({"messages": messages, "tools": tools, **kwargs})
            if self.fail_summary:
                raise RuntimeError("summary down")
            notes = " | ".join(m["content"] for m in messages if m["role"] == "user")
            return {"content": f"Ghi chú: {notes}", "tool_calls": []}
        return super().chat(messages, tools=tools, tool_choice=tool_choice, **kwargs)


def _small_budget(monkeypatch):
    monkeypatch.setattr(config, "HISTORY_BUDGET_TOKENS", 4000)
    monkeypatch.setattr(config, "SUMMARY_MIN_DROP_TOKENS", 50)


FACT_Q = "Ghi nhớ mã MÃ-NHỚ-7781"
FILLER = "x" * 2000


def test_twelve_turn_recall_via_summary(monkeypatch):
    _small_budget(monkeypatch)
    questions = [FACT_Q] + [f"Câu hỏi lượt {i}" for i in range(2, 12)] + ["Mã lúc đầu là gì?"]
    answers = (["Đã ghi nhận mã MÃ-NHỚ-7781."]
               + [f"Đã trả lời lượt {i}. {FILLER}" for i in range(2, 12)]
               + ["Mã lúc đầu là MÃ-NHỚ-7781."])
    llm = SummaryAwareLLM([_say(a) for a in answers])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    for q in questions:
        svc.ask(FakeClient(), "u:recall", q)

    final = llm.calls[-1]["messages"]
    assert final[0]["role"] == "system"
    assert final[1]["role"] == "user"
    assert final[1]["content"].startswith("[Tóm tắt hội thoại trước đó]\n")
    assert "MÃ-NHỚ-7781" in final[1]["content"]
    assert final[2] == {"role": "assistant", "content": "Đã ghi nhận."}
    assert final[-1] == {"role": "user", "content": "Mã lúc đầu là gì?"}
    middle = final[3:-1]
    assert len(middle) >= 2
    assert FACT_Q not in [m["content"] for m in middle]
    for m in middle:
        if m["role"] == "assistant":
            assert m["content"].endswith(FILLER)
    assert llm.summary_calls
    assert llm.summary_calls[0]["max_tokens"] == 700
    assert llm.summary_calls[0]["gate_timeout_s"] == 1.0
    assert llm.summary_calls[0]["tools"] is None
    assert svc._ctx.get("u:recall")[2] > 0


def test_summary_failure_does_not_block_answer(monkeypatch):
    _small_budget(monkeypatch)
    answers = [f"Đã trả lời lượt {i}. {FILLER}" for i in range(1, 8)] + ["Câu cuối."]
    llm = SummaryAwareLLM([_say(a) for a in answers], fail_summary=True)
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    out = None
    for i in range(1, 9):
        out = svc.ask(FakeClient(), "u:sumfail", f"Câu hỏi lượt {i}")

    assert out["answer"] == "Câu cuối."
    assert llm.summary_calls
    assert svc._ctx.get("u:sumfail") == (0, None, 0)


B_IDS = ["PCB_5M1E_20260106_0200", "PCB_5M1E_20260107_0400"]
LIST_B = {"content": "", "tool_calls": [tool_call("list_reports", {"rank": "B"})]}


def test_followup_resolves_report():
    llm = ScriptedLLM([
        LIST_B,
        _say("Có 2 báo cáo hạng B."),
        {"content": "", "tool_calls": [tool_call("get_report_detail", {"report_id": B_IDS[1]})]},
        _say("Báo cáo đang chờ bước 20."),
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    svc.ask(FakeClient(), "u:fu", "Cho tôi các báo cáo B")
    out = svc.ask(FakeClient(), "u:fu", "Cái thứ 2 đang chờ bước nào?")

    assert llm.calls[2]["messages"][-1] == {
        "role": "user",
        "content": "Cái thứ 2 đang chờ bước nào?\n[Hệ thống: báo cáo được nhắc tới = PCB_5M1E_20260107_0400]",
    }
    assert out["tool_calls"][0]["tool"] == "get_report_detail"
    assert out["tool_calls"][0]["args"] == {"report_id": B_IDS[1]}
    assert svc._transcript.messages("u:fu")[2]["content"] == "Cái thứ 2 đang chờ bước nào?"


def test_followup_hint_lets_guard_force_the_tool():
    llm = ScriptedLLM([
        LIST_B,
        _say("Có 2 báo cáo hạng B."),
        _say("Tôi chưa rõ."),
        _say("Báo cáo đang chờ bước 20."),
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    svc.ask(FakeClient(), "u:force", "Cho tôi các báo cáo B")
    out = svc.ask(FakeClient(), "u:force", "Cái thứ 2 đang chờ bước nào?")

    assert out["tool_calls"][0]["tool"] == "get_report_detail"
    assert out["tool_calls"][0]["args"] == {"report_id": B_IDS[1]}
    assert out["answer"] == "Báo cáo đang chờ bước 20."


def test_ambiguous_followup_asks_no_tool_call():
    llm = ScriptedLLM([
        LIST_B,
        _say("Có 2 báo cáo hạng B."),
        _say("Bạn muốn xem báo cáo PCB_5M1E_20260106_0200 hay PCB_5M1E_20260107_0400?"),
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    svc.ask(FakeClient(), "u:amb", "Cho tôi các báo cáo B")
    out = svc.ask(FakeClient(), "u:amb", "Báo cáo đó đang chờ bước nào?")

    assert len(llm.calls) == 3
    assert out["tool_calls"] == []
    assert out["answer"].startswith("Bạn muốn xem báo cáo")
    prompt = llm.calls[2]["messages"]
    assert "không xác định được báo cáo" in prompt[-1]["content"]
    assert "PCB_5M1E_20260106_0200, PCB_5M1E_20260107_0400" in prompt[-1]["content"]
    assert "HỆ THỐNG" not in prompt[0]["content"]


def test_cancelled_turn_keeps_previous_entities():
    started, release = threading.Event(), threading.Event()
    llm = BlockingLLM([
        LIST_B,
        _say("Có 2 báo cáo hạng B."),
        {"content": "", "tool_calls": [tool_call("list_reports", {"rank": "A"})]},
        _say("Có 2 báo cáo hạng A."),
    ], started, release, block_on_call=2)
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    client = FakeClient()

    svc.ask(client, "u:cancel", "Cho tôi các báo cáo B")
    it = svc.ask_stream(client, "u:cancel", "Liệt kê báo cáo hạng A")
    try:
        assert next(it)["type"] == "plan"
        assert [next(it)["type"] for _ in range(3)] == ["tool_start", "tool_end", "llm_wait"]
        assert started.wait(2)
        svc.stop("u:cancel")
    finally:
        release.set()

    assert list(it) == [{"type": "error", "code": "CANCELLED", "message": "Đã dừng theo yêu cầu"}]
    values = svc.get_graph_for_client(client).get_state({"configurable": {"thread_id": "u:cancel"}}).values
    assert values["entities"] == B_IDS
    assert len(svc._transcript.messages("u:cancel")) == 2
