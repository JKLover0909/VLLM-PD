"""MMS service/graph/streaming (S3 Task 3): ask/ask_stream over the LangGraph.

No network, no real LLM: FakeViewsSession (S0) + a ScriptedLLM queued with
prepared chat responses (tool_calls then content), mirroring
``agent/tests/fivem1e/fivem1e_fakes.py``.
"""
import json
import sys
import threading
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[1]))  # agent/ -> import domain.mms
sys.path.insert(0, str(_HERE))  # tests/mms/ -> import fakes

from domain.mms.client import MmsViewClient
from domain.mms.service import MmsService, ThreadBusy
from fakes import FakeViewsSession

FIX = _HERE / "fixtures"


def _envelopes() -> dict:
    return json.loads((FIX / "envelopes.json").read_text(encoding="utf-8"))


def _anchor_payload() -> dict:
    return json.loads((FIX / "anchor.json").read_text(encoding="utf-8"))


class ScriptedLLM:
    """Returns prepared chat responses in order, then repeats the last one."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages, tools=None, tool_choice=None, **kwargs):
        self.calls.append({"messages": messages, "tools": tools, **kwargs})
        if len(self.responses) > 1:
            return self.responses.pop(0)
        return self.responses[0]


class BlockingLLM(ScriptedLLM):
    """ScriptedLLM that blocks one chosen call until the test releases it."""

    def __init__(self, responses, started, release, block_on_call=0):
        super().__init__(responses)
        self.started = started
        self.release = release
        self.block_on_call = block_on_call

    def chat(self, messages, tools=None, tool_choice=None, **kwargs):
        if len(self.calls) == self.block_on_call:
            self.started.set()
            if not self.release.wait(timeout=10):
                raise AssertionError("BlockingLLM: release was not set")
        return super().chat(messages, tools=tools, tool_choice=tool_choice, **kwargs)


def tool_call(name, args):
    return {
        "id": f"call_{name}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


DOWNTIME_CALL = tool_call(
    "get_downtime",
    {"machine_id": "E201-01", "from_date": "2026-12-07", "to_date": "2026-12-07"},
)
DOWNTIME_ANSWER = (
    "Máy E201-01 ngày 2026-12-07 dừng 10 phút (AMBIGUOUS_NAME) và 5 phút (Overheat)."
)


def _service(tmp_path, responses, *, fail_status=None, llm=None):
    session = FakeViewsSession(
        envelopes=_envelopes(), anchor=_anchor_payload(), fail_status=fail_status
    )
    client = MmsViewClient(base_url="http://x", api_key="SECRET", session=session)
    if llm is None:
        llm = ScriptedLLM(responses)
    service = MmsService(
        view_client=client, llm=llm, db_path=tmp_path / "agent.sqlite"
    )
    return service, llm, client


def test_ask_downtime_question_anchored_and_freshness(tmp_path):
    service, _llm, _client = _service(
        tmp_path,
        [
            {"content": "", "tool_calls": [DOWNTIME_CALL]},
            {"content": DOWNTIME_ANSWER},
        ],
    )

    out = service.ask("t1", "Máy E201-01 hôm qua dừng vì lỗi gì, bao nhiêu phút?")

    assert out["thread_id"] == "t1"
    assert "2026-12-07" in out["answer"]
    assert "AMBIGUOUS_NAME" in out["answer"]
    assert "Overheat" in out["answer"]
    assert out["answer"].rstrip().endswith("Số liệu đến 2026-12-08 14:40.")
    assert out["steps"] == ["Tra dừng máy"]
    assert len(out["tool_calls"]) == 1
    executed = out["tool_calls"][0]
    assert executed["tool"] == "get_downtime"
    assert executed["args"] == {
        "machine_id": "E201-01",
        "from_date": "2026-12-07",
        "to_date": "2026-12-07",
    }


def test_ask_japanese_system_and_freshness(tmp_path):
    service, llm, _client = _service(
        tmp_path,
        [
            {"content": "", "tool_calls": [DOWNTIME_CALL]},
            {"content": DOWNTIME_ANSWER},
        ],
    )

    out = service.ask(
        "t1", "Máy E201-01 hôm qua dừng vì lỗi gì, bao nhiêu phút?", ui_language="ja"
    )

    system = llm.calls[0]["messages"][0]["content"]
    assert llm.calls[0]["messages"][0]["role"] == "system"
    assert "日本語" in system
    assert "データ時点:" in out["answer"]
    assert "データ時点: 2026-12-08 14:40" in out["answer"]
    assert "Số liệu đến" not in out["answer"]


def test_ask_stream_japanese(tmp_path):
    service, llm, _client = _service(
        tmp_path,
        [
            {"content": "", "tool_calls": [DOWNTIME_CALL]},
            {"content": DOWNTIME_ANSWER},
        ],
    )

    events = list(
        service.ask_stream("t1", "Máy E201-01 hôm qua dừng vì lỗi gì?", ui_language="jp")
    )
    done = next(e for e in events if e["type"] == "done")
    system = llm.calls[0]["messages"][0]["content"]
    assert "日本語" in system
    assert "データ時点:" in done["result"]["answer"]
    assert "Số liệu đến" not in done["result"]["answer"]


def test_ask_api_down_says_unavailable(tmp_path):
    service, _llm, _client = _service(
        tmp_path,
        [
            {"content": "", "tool_calls": [DOWNTIME_CALL]},
            {"content": "Máy E201-01 dừng 123 phút hôm qua."},
        ],
        fail_status=503,
    )

    out = service.ask("t1", "Máy E201-01 hôm qua dừng bao nhiêu phút?")

    assert "chưa lấy được số liệu" in out["answer"]


def test_ask_stream_emits_tool_and_done_events(tmp_path):
    service, _llm, _client = _service(
        tmp_path,
        [
            {"content": "", "tool_calls": [DOWNTIME_CALL]},
            {"content": DOWNTIME_ANSWER},
        ],
    )

    events = list(service.ask_stream("t1", "Máy E201-01 hôm qua dừng vì lỗi gì?"))
    types = [e["type"] for e in events]

    assert "tool_start" in types
    assert "tool_end" in types
    assert "answer" in types
    assert "done" in types
    done = next(e for e in events if e["type"] == "done")
    assert "Số liệu đến 2026-12-08 14:40" in done["result"]["answer"]


def test_ask_blank_answer_falls_back_after_nudge(tmp_path):
    service, llm, _client = _service(tmp_path, [{"content": ""}, {"content": ""}])

    out = service.ask("t1", "Máy E201-01 đang chạy hay dừng?")

    assert "chưa lấy được số liệu" in out["answer"]
    assert len(llm.calls) == 2  # one nudge retry, then the fallback closes the turn


def test_ask_second_turn_sees_history(tmp_path):
    service, llm, _client = _service(
        tmp_path,
        [
            {"content": "", "tool_calls": [DOWNTIME_CALL]},
            {"content": DOWNTIME_ANSWER},
            {"content": "", "tool_calls": [DOWNTIME_CALL]},
            {"content": DOWNTIME_ANSWER},
        ],
    )
    service.ask("t1", "Máy E201-01 hôm qua dừng vì lỗi gì, bao nhiêu phút?")
    service.ask("t1", "Còn hôm qua nữa, máy dừng bao lâu?")

    second_turn_first_call = llm.calls[2]["messages"]
    contents = [m.get("content") for m in second_turn_first_call]
    assert any(DOWNTIME_ANSWER in (c or "") for c in contents)
    assert "Máy E201-01 hôm qua dừng vì lỗi gì, bao nhiêu phút?" in contents


def test_build_graph_anchor_parse_fallback(tmp_path):
    from datetime import date, datetime

    from domain.mms.client import Anchor
    from domain.mms.graph.build import build_graph

    class StubClient:
        last_anchor = None

        def get_anchor(self):
            return Anchor(
                date(2026, 12, 8), datetime(2026, 12, 8, 14, 40, 13), None
            )

    llm = ScriptedLLM([{"content": "Máy đang chạy."}, {"content": "Máy đang chạy."}])
    graph = build_graph(client=StubClient(), llm=llm)
    result = graph.invoke(
        {"messages": [{"role": "user", "content": "Máy đang chạy hay dừng?"}]}
    )
    assert "Máy đang chạy." in result["answer"]
    assert result["answer"].rstrip().endswith("Số liệu đến 2026-12-08 14:40.")


def test_context_falls_back_to_last_anchor_when_get_anchor_fails(tmp_path):
    from datetime import date, datetime

    from domain.mms.client import Anchor
    from domain.mms.graph.build import build_graph

    class FailingAnchorClient:
        last_anchor = Anchor(date(2026, 12, 8), datetime(2026, 12, 8, 14, 40, 13), None)

        def get_anchor(self):
            raise RuntimeError("views API down")

    llm = ScriptedLLM([{"content": "Máy đang chạy."}, {"content": "Máy đang chạy."}])
    graph = build_graph(client=FailingAnchorClient(), llm=llm)
    result = graph.invoke(
        {"messages": [{"role": "user", "content": "Máy đang chạy hay dừng?"}]}
    )
    assert "Máy đang chạy." in result["answer"]
    system = llm.calls[0]["messages"][0]["content"]
    assert "as_of_date=2026-12-08" in system
    assert "Hôm qua: 2026-12-07" in system


def test_thread_busy_and_stop_sets_cancel(tmp_path):
    started = threading.Event()
    release = threading.Event()
    llm = BlockingLLM(
        [{"content": "Máy E201-01 đang chạy."}, {"content": "Máy E201-01 đang chạy."}],
        started,
        release,
    )
    service, _llm, _client = _service(tmp_path, [], llm=llm)

    stream = service.ask_stream("t1", "Máy E201-01 đang chạy hay dừng?")
    try:
        assert started.wait(timeout=5)
        with pytest.raises(ThreadBusy):
            service.ask("t1", "câu hỏi thứ hai")
        with pytest.raises(ThreadBusy):
            service.ask_stream("t1", "câu hỏi thứ hai")
        service.stop("t1")
        cancel = service._cancels.get("t1")
        assert cancel is not None and cancel.is_set()
    finally:
        release.set()
    events = list(stream)
    assert any(
        e["type"] == "error" and e["code"] == "CANCELLED" for e in events
    ), events


def test_nudge_text_enumerates_get_pm_overdue():
    from domain.mms.graph.nodes import NUDGE_TEXT

    assert "get_pm_overdue" in NUDGE_TEXT


def test_ask_refuses_repeat_get_pm_overdue_with_different_args(tmp_path):
    second_call = tool_call(
        "get_pm_overdue", {"from_date": "2026-12-01", "to_date": "2026-12-07"}
    )
    second_call["id"] = "call_pm_overdue_2"
    service, llm, client = _service(
        tmp_path,
        [
            {"content": "", "tool_calls": [tool_call("get_pm_overdue", {})]},
            {"content": "", "tool_calls": [second_call]},
            {"content": "Có 6 task bảo trì quá hạn."},
        ],
    )

    out = service.ask(
        "t1", "Bao nhiêu task bảo trì đang quá hạn, thuộc nhóm máy nào?"
    )

    assert "Có 6 task bảo trì quá hạn." in out["answer"]
    assert len(out["tool_calls"]) == 1
    assert out["tool_calls"][0]["tool"] == "get_pm_overdue"
    pm_overdue_calls = [
        url
        for url, _params in client.s.calls
        if url.rstrip("/").endswith("/pm-overdue")
    ]
    assert len(pm_overdue_calls) == 1
    third_call_messages = llm.calls[2]["messages"]
    tool_messages = [m for m in third_call_messages if m.get("role") == "tool"]
    assert any("ALREADY_CALLED" in (m.get("content") or "") for m in tool_messages)
