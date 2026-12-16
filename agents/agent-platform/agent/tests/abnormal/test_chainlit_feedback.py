"""Handler Chainlit của Abnormal: feedback_map + on_feedback (stub chainlit, không gọi mạng)."""
import asyncio
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

APPS = Path(__file__).resolve().parents[2] / "apps" / "abnormal"
if str(APPS) not in sys.path:
    sys.path.insert(0, str(APPS))

import deps  # noqa: E402


class _User:
    def __init__(self, identifier, display_name=None, metadata=None):
        self.identifier = identifier
        self.display_name = display_name or identifier
        self.metadata = metadata or {}


class _UserSession:
    def __init__(self):
        self.data = {}

    def get(self, key, default=None):
        return self.data.get(key, default)

    def set(self, key, value):
        self.data[key] = value


class _Session:
    def __init__(self):
        self.thread_id = "thread-1"


class _Message:
    sent: list = []
    seq = 0

    def __init__(self, content="", actions=None, metadata=None, **kwargs):
        _Message.seq += 1
        self.id = f"msg-{_Message.seq}"
        self.content = content
        self.actions = actions or []
        self.metadata = metadata or {}

    async def send(self):
        _Message.sent.append(self)
        return self

    async def update(self):
        return self

    async def stream_token(self, token):
        self.content += token


class _Action:
    def __init__(self, name, payload=None, label=None, value=None):
        self.name, self.payload, self.label, self.value = name, payload or {}, label or name, value


class _Step:
    def __init__(self, name, type="tool", **kwargs):
        self.name, self.type, self.input, self.output = name, type, None, None
        self.is_error = False

    async def send(self):
        return self

    async def update(self):
        return self


def _make_stub():
    cl = types.ModuleType("chainlit")
    cl.user_session = _UserSession()
    cl.context = SimpleNamespace(session=_Session())
    cl.Message = _Message
    cl.Action = _Action
    cl.Step = _Step
    cl.User = _User
    cl.handlers = {}
    cl.sent_messages = _Message.sent

    def _decorator(name):
        def register(fn):
            cl.handlers[name] = fn
            return fn
        return register

    for name in ("password_auth_callback", "on_chat_start", "on_message", "on_stop",
                 "on_feedback", "set_starters", "data_layer"):
        setattr(cl, name, _decorator(name))

    def action_callback(name):
        def register(fn):
            cl.handlers[f"action:{name}"] = fn
            return fn
        return register

    cl.action_callback = action_callback

    def make_async(fn):
        async def run(*args, **kwargs):
            return fn(*args, **kwargs)
        return run

    cl.make_async = make_async
    return cl


@pytest.fixture(scope="module")
def app():
    import chainlit.data.storage_clients.base  # noqa: F401 — cache module thật trước khi cài stub
    stub = _make_stub()
    sys.modules["chainlit"] = stub
    sys.modules.pop("chainlit_app", None)
    import chainlit_app  # noqa: PLC0415 — chỉ import sau khi đã cài stub
    yield chainlit_app, stub
    sys.modules.pop("chainlit_app", None)
    sys.modules.pop("chainlit", None)


@pytest.fixture(autouse=True)
def clean(app):
    module, stub = app
    stub.user_session.data.clear()
    _Message.sent.clear()
    stub.context.session.thread_id = "thread-1"
    yield


class StreamSVC:
    def __init__(self, events):
        self.events = events
        self.asked = []

    def ask_stream(self, client, thread_id, text):
        self.asked.append((thread_id, text))
        return iter(self.events)


class FeedbackSVC:
    def __init__(self):
        self.calls = []

    def feedback(self, username, thread_id, message_id, score, comment=None):
        self.calls.append((username, thread_id, message_id, score, comment))


def test_on_feedback_maps_for_id_and_zero_is_minus_one(app, monkeypatch):
    module, stub = app
    svc = FeedbackSVC()
    monkeypatch.setattr(deps, "SVC", svc)
    stub.user_session.set("user", _User("admin"))
    stub.user_session.set("feedback_map", {"cl-answer": "mid-1"})

    asyncio.run(module.on_feedback(SimpleNamespace(forId="cl-answer", value=0, comment="sai số")))
    assert svc.calls == [("admin", "admin:thread-1", "mid-1", -1, "sai số")]

    asyncio.run(module.on_feedback(SimpleNamespace(forId="không-có", value=1, comment=None)))
    assert len(svc.calls) == 1


def test_ask_maps_answer_and_run_id_for_feedback(app, monkeypatch):
    module, stub = app
    monkeypatch.setattr(deps, "SVC", StreamSVC([
        {"type": "answer", "text": "Có 2 sự cố.", "message_id": "mid-9", "tool_calls": []},
        {"type": "done"}]))
    stub.context.current_run = SimpleNamespace(id="run-42")
    stub.user_session.set("user", _User("admin"))

    asyncio.run(module._ask(SimpleNamespace(), "admin:thread-1", "hỏi"))

    fmap = stub.user_session.get("feedback_map")
    assert fmap["run-42"] == "mid-9"
    assert "mid-9" in fmap.values()


def test_ask_without_message_id_leaves_map_empty(app, monkeypatch):
    module, stub = app
    monkeypatch.setattr(deps, "SVC", StreamSVC([
        {"type": "answer", "text": "ok", "message_id": "", "tool_calls": []},
        {"type": "done"}]))

    asyncio.run(module._ask(SimpleNamespace(), "admin:thread-1", "hỏi"))

    assert not stub.user_session.get("feedback_map")
