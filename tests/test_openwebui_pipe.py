"""Offline tests for the Open WebUI -> Meibook pipe (no network, no Open WebUI)."""

import asyncio
import importlib.util
import json
from pathlib import Path

import httpx
import pytest

PIPE_PATH = Path(__file__).resolve().parents[1] / "integrations" / "openwebui" / "meibook_pipe.py"
spec = importlib.util.spec_from_file_location("meibook_pipe", PIPE_PATH)
mp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mp)


class FakeValves:
    def __init__(self, employee="123456", language="vi"):
        self.EMPLOYEE_ID = employee
        self.LANGUAGE = language


def sse(*events):
    return "".join(f"data: {json.dumps(e, ensure_ascii=False)}\n\n" for e in events)


def make_pipe(handler):
    """Pipe whose httpx client is backed by an in-memory transport."""
    pipe = mp.Pipe()
    transport = httpx.MockTransport(handler)
    real_client = httpx.AsyncClient

    def client_factory(*args, **kwargs):
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    return pipe, client_factory


async def collect(gen):
    return [chunk async for chunk in gen]


def run_pipe(monkeypatch, handler, body, **kwargs):
    pipe, factory = make_pipe(handler)
    monkeypatch.setattr(mp.httpx, "AsyncClient", factory)
    events = []

    async def emitter(event):
        events.append(event)

    async def go():
        result = await pipe.pipe(body, __event_emitter__=emitter, **kwargs)
        if isinstance(result, str):
            return result, events
        return "".join(await collect(result)), events

    return asyncio.run(go())


def test_split_messages_takes_last_user_turn_and_prior_history():
    question, history = mp.split_messages([
        {"role": "system", "content": "ignored"},
        {"role": "user", "content": "Câu 1"},
        {"role": "assistant", "content": [{"type": "text", "text": "Trả lời 1"}]},
        {"role": "user", "content": "Câu 2"},
    ])
    assert question == "Câu 2"
    assert history == [
        {"role": "user", "content": "Câu 1"},
        {"role": "assistant", "content": "Trả lời 1"},
    ]


def test_parse_model_maps_ids_to_mode_and_topic():
    assert mp.parse_model("meibook.mes") == ("mes", None)
    assert mp.parse_model("meibook.research__accounting") == ("research", "accounting")
    assert mp.parse_model("qa") == ("qa", None)


def test_session_is_stable_per_chat_and_valid_uuid():
    a = mp.session_for("chat-1", "user-1")
    assert a == mp.session_for("chat-1", "user-9")
    assert a != mp.session_for("chat-2", "user-1")
    assert str(mp.uuid.UUID(a)) == a


def test_background_tasks_never_reach_meibook(monkeypatch):
    def handler(request):
        raise AssertionError("Meibook must not be called for title/tag tasks")

    text, _ = run_pipe(
        monkeypatch, handler,
        {"model": "meibook.mkac", "messages": [{"role": "user", "content": "x"}]},
        __task__="title_generation",
    )
    assert text == ""


def test_stream_maps_tokens_status_and_sources(monkeypatch):
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        body = sse(
            {"type": "status", "message": "Đang tìm tài liệu"},
            {"type": "sources", "sources": [{"file": "quy-dinh.pdf", "page": 3, "preview": "Điều 5"}]},
            {"type": "meta", "model": "auto", "mode": "mkac"},
            {"type": "token", "content": "Làm thêm "},
            {"type": "token", "content": "tối đa 40 giờ."},
            {"type": "done"},
        )
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    text, events = run_pipe(
        monkeypatch, handler,
        {"model": "meibook.mkac", "messages": [
            {"role": "user", "content": "Trước"}, {"role": "assistant", "content": "Đáp"},
            {"role": "user", "content": "Quy định OT?"}]},
        __user__={"id": "u1", "valves": FakeValves("123456", "ja")},
        __chat_id__="chat-42",
    )
    assert text == "Làm thêm tối đa 40 giờ."
    assert seen["url"].endswith("/query/stream")
    assert seen["body"]["mode"] == "mkac"
    assert seen["body"]["employee_id"] == "123456"
    assert seen["body"]["ui_language"] == "ja"
    assert seen["body"]["question"] == "Quy định OT?"
    assert seen["body"]["conversation_context"] == [
        {"role": "user", "content": "Trước"}, {"role": "assistant", "content": "Đáp"}]
    statuses = [e["data"]["description"] for e in events if e["type"] == "status"]
    assert "Đang tìm tài liệu" in statuses
    assert events[-1] == {"type": "status", "data": {"description": "Hoàn tất", "done": True}}
    sources = [e for e in events if e["type"] == "source"]
    assert sources and sources[0]["data"]["source"]["name"] == "quy-dinh.pdf (trang 3)"


def test_research_topic_and_qa_flags_are_sent(monkeypatch):
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, text=sse({"type": "done"}))

    run_pipe(monkeypatch, handler,
             {"model": "meibook.research__accounting", "messages": [{"role": "user", "content": "q"}]})
    run_pipe(monkeypatch, handler,
             {"model": "meibook.qa", "messages": [{"role": "user", "content": "q"}]})
    assert bodies[0]["research_scope"] == "topic"
    assert bodies[0]["research_topic"] == "accounting"
    assert bodies[1]["qa_reset_context"] is True


def test_http_error_is_shown_not_raised(monkeypatch):
    def handler(request):
        return httpx.Response(403, json={"detail": {"code": "QA_GUEST_NOT_ALLOWED", "message": "Khách không dùng được QA"}})

    text, events = run_pipe(monkeypatch, handler,
                            {"model": "meibook.qa", "messages": [{"role": "user", "content": "q"}]})
    assert "HTTP 403" in text and "Khách không dùng được QA" in text
    assert events[-1]["data"]["done"] is True


def test_connection_failure_is_reported(monkeypatch):
    def handler(request):
        raise httpx.ConnectError("refused")

    text, _ = run_pipe(monkeypatch, handler,
                       {"model": "meibook.mes", "messages": [{"role": "user", "content": "q"}]})
    assert "Không kết nối được Meibook" in text


def test_pipes_lists_base_modes_and_ready_research_topics(monkeypatch):
    def handler(request):
        assert request.url.path == "/research/topics"
        return httpx.Response(200, json={"topics": [
            {"id": "accounting", "label_vi": "Kế toán", "ready": True},
            {"id": "draft", "label_vi": "Nháp", "ready": False},
        ]})

    pipe, factory = make_pipe(handler)
    monkeypatch.setattr(mp.httpx, "AsyncClient", factory)
    ids = [m["id"] for m in asyncio.run(pipe.pipes())]
    assert ids[:5] == ["mkac", "mes", "wms", "cctvai", "qa"]
    assert "research__accounting" in ids and "research__draft" not in ids


@pytest.mark.parametrize("status", [500, None])
def test_pipes_survives_meibook_down(monkeypatch, status):
    def handler(request):
        if status is None:
            raise httpx.ConnectError("down")
        return httpx.Response(status)

    pipe, factory = make_pipe(handler)
    monkeypatch.setattr(mp.httpx, "AsyncClient", factory)
    assert [m["id"] for m in asyncio.run(pipe.pipes())] == ["mkac", "mes", "wms", "cctvai", "qa"]
