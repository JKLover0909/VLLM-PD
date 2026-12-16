import threading

from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e import config
from domain.fivem1e.context import SUMMARY_SYSTEM
from domain.fivem1e.service import Fivem1eService
from fivem1e_fakes import FakeClient, ScriptedLLM

NOTICE = {"type": "plan", "label": "Đang tóm tắt hội thoại", "steps": ["tóm tắt hội thoại"]}


class BlockingSummaryLLM(ScriptedLLM):
    """Blocks summary calls until released; every other call goes to the script."""

    def __init__(self, responses, release: threading.Event):
        super().__init__(responses)
        self.release = release
        self.summary_calls = 0

    def chat(self, messages, tools=None, tool_choice=None, **kwargs):
        if messages and messages[0].get("content") == SUMMARY_SYSTEM:
            self.summary_calls += 1
            if not self.release.wait(5):
                raise AssertionError("summary not released")
            return {"content": "Ghi chú.", "tool_calls": []}
        return super().chat(messages, tools=tools, tool_choice=tool_choice, **kwargs)


def test_summary_notice_arrives_before_the_summary_llm_returns(monkeypatch):
    monkeypatch.setattr(config, "HISTORY_BUDGET_TOKENS", 4000)
    monkeypatch.setattr(config, "SUMMARY_MIN_DROP_TOKENS", 50)
    release = threading.Event()
    llm = BlockingSummaryLLM([{"content": "Câu cuối.", "tool_calls": []}], release)
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    for i in range(8):
        svc._transcript.append_turn("u:sum", user_text=f"Câu {i}", answer=f"Đáp {i}. " + "x" * 4000)

    it = svc.ask_stream(FakeClient(), "u:sum", "Câu hỏi mới")
    box: list[dict] = []
    reader = threading.Thread(target=lambda: box.append(next(it)), daemon=True)
    reader.start()
    reader.join(2)
    try:
        assert box == [NOTICE]
    finally:
        release.set()
    reader.join(5)
    rest = list(it)
    assert llm.summary_calls == 1
    assert [e["type"] for e in rest][-2:] == ["answer", "done"]
    assert rest[-1]["result"]["answer"] == "Câu cuối."


def test_no_summary_no_notice():
    svc = Fivem1eService(llm=ScriptedLLM([{"content": "Chào.", "tool_calls": []}]),
                         checkpointer=MemorySaver())
    events = list(svc.ask_stream(FakeClient(), "u:nosum", "Xin chào"))
    assert [e for e in events if e.get("label") == NOTICE["label"]] == []
