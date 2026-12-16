"""Handler Chainlit với stub `chainlit` tối thiểu — không cần UI runtime, không gọi mạng."""
import asyncio
import datetime as dt
import threading
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

APPS = Path(__file__).resolve().parents[2] / "apps" / "msm"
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

    def __init__(self, content="", actions=None, metadata=None, elements=None, **kwargs):
        _Message.seq += 1
        self.id = f"msg-{_Message.seq}"
        self.content = content
        self.actions = actions or []
        self.metadata = metadata or {}
        self.elements = elements or []

    async def send(self):
        _Message.sent.append(self)
        return self

    async def update(self):
        return self

    async def stream_token(self, token):
        self.content += token


class _Action:
    sent: list = []
    removed: list = []

    def __init__(self, name, payload=None, label=None):
        self.name = name
        self.payload = payload or {}
        self.label = label or name

    async def remove(self):
        _Action.removed.append(self)

    async def send(self, for_id=None):
        self.for_id = for_id
        _Action.sent.append(self)
        return self


class _Step:
    created: list = []

    def __init__(self, name, type="tool", **kwargs):
        self.name, self.type, self.input, self.output = name, type, None, None
        self.start = self.end = self.parent_id = None
        self.is_error = False
        self.closed = False
        _Step.created.append(self)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def send(self):
        return self

    async def update(self):
        self.closed = True
        return self

class _CustomElement:
    def __init__(self, *, name, props=None, display="inline"):
        self.name, self.props, self.display = name, props or {}, display

class _File:
    def __init__(self, *, name, path=None, display="inline", **kwargs):
        self.name, self.path, self.display = name, path, display


def _make_stub():
    cl = types.ModuleType("chainlit")
    cl.user_session = _UserSession()
    cl.context = SimpleNamespace(session=_Session())
    cl.Message = _Message
    cl.Action = _Action
    cl.Step = _Step
    cl.CustomElement = _CustomElement
    cl.File = _File
    cl.User = _User
    cl.handlers = {}
    cl.sent_messages = _Message.sent
    cl.sent_actions = _Action.sent

    def _decorator(name):
        def register(fn):
            cl.handlers[name] = fn
            return fn
        return register

    cl.password_auth_callback = _decorator("auth")
    cl.on_chat_start = _decorator("start")
    cl.on_message = _decorator("message")
    cl.on_stop = _decorator("stop")
    cl.on_chat_resume = _decorator("resume")
    cl.on_feedback = _decorator("feedback")
    cl.on_logout = _decorator("logout")
    cl.set_starters = _decorator("starters")
    cl.data_layer = _decorator("data_layer")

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
    _Action.sent.clear()
    _Action.removed.clear()
    _Step.created.clear()
    stub.context.session.thread_id = "thread-1"
    deps.CLIENTS_BY_USER.clear()
    yield


def _client(username="admin"):
    from fakes import FakeClient
    from conftest import _tables
    return FakeClient(_tables(), username=username)


def test_require_client_none_when_missing_and_warns(app):
    module, stub = app
    stub.user_session.set("user", _User("admin"))

    result = asyncio.run(module.require_client())

    assert result is None
    assert any("Phiên MSM không còn" in m.content for m in stub.sent_messages)


def test_action_payload_thread_is_ignored(app, monkeypatch):
    module, stub = app
    calls = []

    class FakeSVC:
        def confirm(self, client, thread_id, action_id):
            calls.append((thread_id, action_id))
            return {"answer": "Đã đổi trạng thái.", "result": {"ok": True, "steps": []}}

    monkeypatch.setattr(deps, "SVC", FakeSVC())
    stub.user_session.set("user", _User("admin"))
    stub.user_session.set("cards", {"a1": "card-1"})
    deps.CLIENTS_BY_USER["admin"] = _client()

    action = _Action("confirm", payload={"action_id": "a1", "thread_id": "bob:ke-gian"})
    asyncio.run(module.on_confirm(action))

    assert calls == [("admin:thread-1", "a1")]
    assert action in _Action.removed
    assert any("thành công" in m.content for m in stub.sent_messages)


def test_api_error_resends_both_actions_on_old_card(app, monkeypatch):
    module, stub = app

    class FakeSVC:
        def confirm(self, client, thread_id, action_id):
            return {"answer": "MSM lỗi", "result": {"ok": False, "error": "API", "message": "timeout"}}

    monkeypatch.setattr(deps, "SVC", FakeSVC())
    stub.user_session.set("user", _User("admin"))
    stub.user_session.set("cards", {"a1": "card-1"})
    deps.CLIENTS_BY_USER["admin"] = _client()

    asyncio.run(module.on_confirm(_Action("confirm", payload={"action_id": "a1"})))

    assert [a.name for a in stub.sent_actions] == ["confirm", "cancel"]
    assert all(a.for_id == "card-1" for a in stub.sent_actions)
    assert any("lỗi tạm thời" in m.content for m in stub.sent_messages)


def test_resume_reattaches_valid_cards_before_client_check(app, monkeypatch):
    """Sau khi server khởi động lại: vẫn gắn lại nút của thẻ còn hạn, chỉ hoãn tin nhắn báo thiếu client."""
    module, stub = app

    async def _notice(text):
        notices.append(text)

    notices = []
    monkeypatch.setattr(module, "_notice_later", _notice)
    preview = {"action_id": "a1",
               "expires_at": (module.domain.now() + dt.timedelta(minutes=5)).isoformat()}
    monkeypatch.setattr(deps, "SVC", SimpleNamespace(pending=lambda _tid: [preview]))
    stub.user_session.set("user", _User("admin"))
    stub.user_session.set("cards", {"a1": "card-1"})

    asyncio.run(module.on_chat_resume({"metadata": {}}))

    assert [a.name for a in stub.sent_actions] == ["confirm", "cancel"]
    assert all(a.for_id == "card-1" for a in stub.sent_actions)
    assert stub.sent_messages == []                 # Chainlit sẽ thay bằng lịch sử, không gửi trong callback
    assert notices == [module.MSG_NO_CLIENT]


def test_decision_without_client_keeps_actions_and_warns(app):
    module, stub = app
    stub.user_session.set("user", _User("admin"))
    action = _Action("confirm", payload={"action_id": "a1"})

    asyncio.run(module.on_confirm(action))

    assert action not in _Action.removed
    assert any(module.MSG_NO_CLIENT in m.content for m in stub.sent_messages)


def test_logout_removes_cached_client(app, monkeypatch):
    module, stub = app
    deps.CLIENTS_BY_USER["admin"] = _client()
    monkeypatch.setattr(module, "_logout_username", lambda _request: "admin")

    asyncio.run(module.on_logout(None, None))

    assert "admin" not in deps.CLIENTS_BY_USER


def test_brand_config_and_assets():
    from PIL import Image

    config_text = (APPS / ".chainlit" / "config.toml").read_text(encoding="utf-8")
    assert 'name = "MSM Agent"' in config_text

    avatar = APPS / "public" / "avatars" / "msm_agent.png"
    assert Image.open(avatar).size == (64, 64)
    for name in ("logo_light.png", "logo_dark.png"):
        assert Image.open(APPS / "public" / name).size == (360, 80)


def test_auth_callback_offloads_signin_and_lowercases_username(app, monkeypatch):
    module, stub = app
    events = []

    def tracking_make_async(fn):
        async def run(*args, **kwargs):
            events.append("offload")
            return fn(*args, **kwargs)
        return run

    class FakeMsmClient:
        def __init__(self, username, password):
            self.username = username

        def signin(self):
            events.append("signin")
            return {"fullName": "Admin"}

    monkeypatch.setattr(stub, "make_async", tracking_make_async)
    monkeypatch.setattr(module, "MsmClient", FakeMsmClient)

    info = asyncio.run(module.auth_callback("Admin", "pw"))

    assert info.identifier == "admin"
    assert deps.CLIENTS_BY_USER["admin"].username == "admin"
    assert events == ["offload", "signin"]


def test_element_bytes_reads_file_via_threadpool(app, tmp_path, monkeypatch):
    module, stub = app
    path = tmp_path / "cert.png"
    path.write_bytes(b"png-bytes")
    events = []

    def tracking_make_async(fn):
        async def run(*args, **kwargs):
            events.append(getattr(fn, "__name__", ""))
            return fn(*args, **kwargs)
        return run

    monkeypatch.setattr(stub, "make_async", tracking_make_async)
    element = SimpleNamespace(name="cert.png", mime="image/png", content=None, path=str(path))

    name, mime, data = asyncio.run(module._element_bytes(element))

    assert (name, mime, data) == ("cert.png", "image/png", b"png-bytes")
    assert "read_bytes" in events


def test_unexpected_decision_error_warns_and_reattaches_card(app, monkeypatch):
    module, stub = app

    class FakeSVC:
        def confirm(self, client, thread_id, action_id):
            raise RuntimeError("boom")

    monkeypatch.setattr(deps, "SVC", FakeSVC())
    stub.user_session.set("user", _User("admin"))
    stub.user_session.set("cards", {"a1": "card-1"})
    deps.CLIENTS_BY_USER["admin"] = _client()

    asyncio.run(module.on_confirm(_Action("confirm", payload={"action_id": "a1"})))

    assert any(m.content == "Lỗi không mong đợi. Thẻ vẫn còn — thử lại sau."
               for m in stub.sent_messages)
    assert "boom" not in _texts(stub)
    assert [a.name for a in stub.sent_actions] == ["confirm", "cancel"]


def test_thread_busy_does_not_reattach_actions(app, monkeypatch):
    module, stub = app
    from domain.msm.service import ThreadBusy

    class FakeSVC:
        def confirm(self, client, thread_id, action_id):
            raise ThreadBusy(thread_id)

    monkeypatch.setattr(deps, "SVC", FakeSVC())
    stub.user_session.set("user", _User("admin"))
    stub.user_session.set("cards", {"a1": "card-1"})
    deps.CLIENTS_BY_USER["admin"] = _client()

    asyncio.run(module.on_confirm(_Action("confirm", payload={"action_id": "a1"})))

    assert stub.sent_actions == []
    assert any(module.MSG_BUSY in m.content for m in stub.sent_messages)


def test_feedback_value_zero_is_minus_one_and_unknown_for_id_ignored(app, monkeypatch):
    module, stub = app
    calls = []

    class FakeSVC:
        def feedback(self, username, thread_id, message_id, score, comment=None):
            calls.append((username, thread_id, message_id, score, comment))
            return 1

    monkeypatch.setattr(deps, "SVC", FakeSVC())
    stub.user_session.set("user", _User("admin"))
    stub.user_session.set("feedback_map", {"cl-answer": "mid-1"})

    asyncio.run(module.on_feedback(SimpleNamespace(forId="cl-answer", value=0, comment="sai số")))
    assert calls == [("admin", "admin:thread-1", "mid-1", -1, "sai số")]

    asyncio.run(module.on_feedback(SimpleNamespace(forId="không-có", value=1, comment=None)))
    assert len(calls) == 1


def test_ask_maps_run_step_id_for_feedback(app, monkeypatch):
    """Chainlit 2.12: Feedback.forId là id bước run 'on_message' — phải map được về message_id của agent."""
    module, stub = app

    monkeypatch.setattr(deps, "SVC", StreamSVC([{"type": "done", "result": {
        "answer": "ok", "message_id": "mid-9", "tool_calls": [], "pending": [],
        "views": [], "forms": []}}]))
    stub.context.current_run = SimpleNamespace(id="run-42")
    stub.user_session.set("user", _User("admin"))
    asyncio.run(module._ask(_client(), "admin:thread-1", "câu hỏi"))
    fmap = stub.user_session.get("feedback_map")
    assert fmap["run-42"] == "mid-9"
    assert "mid-9" in fmap.values()

import chainlit_ui  # noqa: E402
from domain.msm.service import ThreadBusy  # noqa: E402

DONE = {"type": "done", "result": {
    "answer": "Có 2 máy quá hạn.", "message_id": "mid-1", "pending": [], "pending_ids": [],
    "tool_calls": [{"tool": "search_machines", "args": {"display_status": "Overdue"}}],
    "views": [], "forms": []}}

class StreamSVC:
    def __init__(self, events=(), busy=False):
        self.events, self.busy, self.asked, self.stopped = events, busy, [], []

    def ask_stream(self, client, thread_id, text, page=None, machine_id=None):
        if self.busy:
            raise ThreadBusy(thread_id)
        self.asked.append((thread_id, text))
        return iter(self.events) if isinstance(self.events, (list, tuple)) else self.events

    def stop(self, thread_id):
        self.stopped.append(thread_id)

def _login(stub):
    stub.user_session.set("user", _User("admin"))
    deps.CLIENTS_BY_USER["admin"] = _client()

def _texts(stub):
    return [m.content for m in stub.sent_messages]

def _ask_text(module, text="hi"):
    asyncio.run(module.on_message(SimpleNamespace(content=text, elements=[])))

def test_stream_steps_and_answer(app, monkeypatch):
    module, stub = app
    monkeypatch.setattr(deps, "SVC", StreamSVC([
        {"type": "plan", "label": "x"},
        {"type": "tool_start", "tool": "search_machines", "label": "Đang tìm máy"},
        {"type": "tool_end", "tool": "search_machines", "error": None},
        {"type": "answer", "text": "Có 2 máy quá hạn."}, DONE]))
    _login(stub)
    _ask_text(module, "máy quá hạn")
    tool = [s for s in _Step.created if s.name == "Đã tìm máy"][0]
    assert (tool.output, tool.type, tool.closed) == ("Xong", "tool", True)
    assert tool.start and tool.end
    assert all(s.closed for s in _Step.created)
    assert [s.name for s in _Step.created] == ["Đã phân tích câu hỏi", "Đã tìm máy"]
    answer = [m for m in stub.sent_messages if m.content.startswith("Có 2 máy")][0]
    assert answer.metadata["message_id"] == "mid-1"
    assert [a.name for a in answer.actions] == ["suggest", "suggest"]
    assert "mid-1" in stub.user_session.get("feedback_map").values()

def test_answer_event_streams_chunks_then_uses_done_text(app, monkeypatch):
    module, stub = app
    chunks = []
    original = _Message.stream_token
    async def record(message, token):
        chunks.append(token)
        await original(message, token)
    monkeypatch.setattr(_Message, "stream_token", record)
    final = "authoritative answer"
    monkeypatch.setattr(deps, "SVC", StreamSVC([
        {"type": "answer", "text": "word " * 24},
        {"type": "done", "result": {**DONE["result"], "answer": final}}]))
    _login(stub)
    _ask_text(module)
    assert len(chunks) >= 3
    assert [message for message in stub.sent_messages if message.metadata.get("message_id")][-1].content == final

def test_status_step_reopens_after_tool_round(app, monkeypatch):
    module, stub = app
    monkeypatch.setattr(deps, "SVC", StreamSVC([
        {"type": "llm_wait", "step": 0},
        {"type": "tool_start", "tool": "get_overview", "label": "Đang xem tổng quan"},
        {"type": "tool_end", "tool": "get_overview", "error": None},
        {"type": "llm_wait", "step": 1}, {"type": "answer", "text": "ok"}, DONE]))
    _login(stub)
    _ask_text(module)
    assert [s.name for s in _Step.created].count("Đã suy nghĩ") == 2
    assert all(s.closed for s in _Step.created)

def test_stream_busy_before_start(app, monkeypatch):
    module, stub = app
    monkeypatch.setattr(deps, "SVC", StreamSVC(busy=True))
    _login(stub)
    _ask_text(module)
    assert module.MSG_BUSY in _texts(stub)

def test_stream_without_done_marks_incomplete(app, monkeypatch):
    module, stub = app
    monkeypatch.setattr(deps, "SVC", StreamSVC([{"type": "answer", "text": "Đang"}]))
    _login(stub)
    _ask_text(module)
    assert any("chưa xong" in t for t in _texts(stub))
    assert not any(m.actions for m in stub.sent_messages)
    assert not stub.user_session.get("feedback_map")

def test_stream_cancelled_says_stopped(app, monkeypatch):
    module, stub = app
    monkeypatch.setattr(deps, "SVC", StreamSVC([
        {"type": "tool_start", "tool": "get_overview", "label": "Đang xem tổng quan"},
        {"type": "error", "code": "CANCELLED", "message": "Đã dừng theo yêu cầu"}]))
    _login(stub)
    _ask_text(module)
    assert chainlit_ui.STOPPED in _texts(stub)
    assert [s.output for s in _Step.created if s.name == "Đang xem tổng quan"] == ["Chưa xong"]

def test_stream_task_cancel_closes_steps(app, monkeypatch):
    module, stub = app
    gate = threading.Event()
    def events():
        yield {"type": "tool_start", "tool": "get_overview", "label": "Đang xem tổng quan"}
        gate.wait(2)
    monkeypatch.setattr(deps, "SVC", StreamSVC(events()))
    _login(stub)
    async def run():
        task = asyncio.create_task(module._ask(_client(), "admin:thread-1", "hi"))
        for _ in range(100):
            await asyncio.sleep(0.01)
            if _Step.created:
                break
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        gate.set()
    asyncio.run(run())
    assert [s.output for s in _Step.created] == ["Chưa xong"]
    assert any(chainlit_ui.STOPPED in t for t in _texts(stub))

def test_stream_iterator_exception_shows_internal(app, monkeypatch):
    module, stub = app
    def events():
        yield {"type": "tool_start", "tool": "get_overview", "label": "Đang xem tổng quan"}
        raise RuntimeError("boom")
    monkeypatch.setattr(deps, "SVC", StreamSVC(events()))
    _login(stub)
    _ask_text(module)
    assert "Lỗi hệ thống, vui lòng thử lại." in _texts(stub)
    assert all(s.closed for s in _Step.created)

def test_stream_view_attaches_csv(app, monkeypatch, tmp_path):
    module, stub = app
    f = tmp_path / "v.csv"
    f.write_text("a")
    from domain.msm.insight import export
    monkeypatch.setattr(export, "path_for", lambda eid: f)
    view = {"kind": "table", "title": "Máy quá hạn", "columns": ["Mã máy"], "rows": [["May9"]],
            "total": 1, "export_id": "e" * 32}
    done = {"type": "done", "result": {**DONE["result"], "views": [view]}}
    monkeypatch.setattr(deps, "SVC", StreamSVC([done]))
    _login(stub)
    _ask_text(module)
    answer = [m for m in stub.sent_messages if m.content.startswith("Có 2 máy")][0]
    assert "| May9 |" in answer.content
    assert [(e.name, e.path) for e in answer.elements] == [("may-qua-han.csv", str(f))]

def test_stream_legacy_done_only_renders_tool_steps(app, monkeypatch):
    module, stub = app
    legacy = {"type": "done", "result": {"answer": "ok", "message_id": "", "pending": [],
                                         "tool_calls": [{"tool": "get_overview", "args": {}}]}}
    monkeypatch.setattr(deps, "SVC", StreamSVC([legacy]))
    _login(stub)
    _ask_text(module)
    assert [s.name for s in _Step.created] == ["Đã xem tổng quan"]
    assert "ok" in _texts(stub)

def test_stream_form_is_custom_element(app, monkeypatch):
    module, stub = app
    from domain.msm import forms
    form = {"kind": "change_status", "schema": forms.form_schema("change_status"),
            "initial": {"machine_id": "May9"}}
    done = {"type": "done", "result": {**DONE["result"], "forms": [form]}}
    monkeypatch.setattr(deps, "SVC", StreamSVC([done]))
    _login(stub)
    _ask_text(module)
    el = [e for m in stub.sent_messages for e in m.elements if isinstance(e, _CustomElement)][0]
    assert (el.name, el.display, el.props["kind"]) == ("ActionForm", "inline", "change_status")
    assert el.props["initial"]["machine_id"] == "May9"

PREVIEW = {"action_id": "a1", "kind": "change_status", "machineId": "May9", "summary": "Đổi",
           "api_chain": [], "expires_at": "2099-01-01T00:00:00+07:00",
           "params": {"machine_id": "May9", "status": "Scrap", "has_attachment": False}}

class FormSVC:
    def __init__(self, result=None, exc=None):
        self.result, self.exc, self.calls = result, exc, []
    def propose(self, client, thread_id, kind, values):
        self.calls.append(("propose", thread_id, kind, values))
        if self.exc: raise self.exc
        return self.result
    def revise(self, client, thread_id, action_id, values):
        self.calls.append(("revise", thread_id, action_id, values))
        if self.exc: raise self.exc
        return self.result
    def lookup(self, client, thread_id, kind, q):
        if self.exc: raise self.exc
        return [{"value": "QA", "label": "QA"}]
    def pending(self, thread_id):
        return [PREVIEW]

def _submit(module, payload):
    return asyncio.run(module.on_form_submit(_Action("form_submit", payload=payload)))

def test_form_submit_propose_posts_card(app, monkeypatch):
    module, stub = app
    svc = FormSVC({"pending": PREVIEW})
    monkeypatch.setattr(deps, "SVC", svc)
    _login(stub)
    res = _submit(module, {"kind": "change_status", "values": {"machine_id": "May9", "status": "Scrap"}})
    assert res == {"pending": PREVIEW}
    assert svc.calls == [("propose", "admin:thread-1", "change_status", {"machine_id": "May9", "status": "Scrap"})]
    assert [a.name for a in stub.sent_messages[-1].actions] == ["confirm", "cancel", "edit"]

def test_form_submit_card_send_failure_still_returns_result(app, monkeypatch):
    module, stub = app
    result = {"pending": PREVIEW}
    monkeypatch.setattr(deps, "SVC", FormSVC(result))
    async def fail_post(_preview):
        raise RuntimeError("send failed")
    monkeypatch.setattr(module, "_post_pending_card", fail_post)
    _login(stub)
    assert _submit(module, {"kind": "change_status", "values": {}}) == result

def test_form_submit_with_action_id_calls_revise(app, monkeypatch):
    module, stub = app
    svc = FormSVC({"pending": {**PREVIEW, "action_id": "a2"}})
    monkeypatch.setattr(deps, "SVC", svc)
    _login(stub)
    _submit(module, {"kind": "change_status", "values": {"status": "Broken"}, "action_id": "a1"})
    assert svc.calls == [("revise", "admin:thread-1", "a1", {"status": "Broken"})]

def test_form_submit_ignores_payload_thread(app, monkeypatch):
    module, stub = app
    svc = FormSVC({"errors": {"status": "x"}})
    monkeypatch.setattr(deps, "SVC", svc)
    _login(stub)
    res = _submit(module, {"kind": "change_status", "values": {}, "thread_id": "bob:t"})
    assert res == {"errors": {"status": "x"}}
    assert svc.calls[0][:2] == ("propose", "admin:thread-1")
    assert stub.sent_messages == []

def test_form_submit_busy_returns_error_dict(app, monkeypatch):
    module, stub = app
    monkeypatch.setattr(deps, "SVC", FormSVC(exc=ThreadBusy("admin:thread-1")))
    _login(stub)
    assert _submit(module, {"kind": "change_status", "values": {}}) == {"error": "BUSY", "message": module.MSG_BUSY}
    assert stub.sent_messages == []

def test_form_submit_api_error_is_localized(app, monkeypatch):
    from domain.msm.client import MsmApiError
    module, _ = app
    monkeypatch.setattr(deps, "SVC", FormSVC(exc=MsmApiError("HTTP 404 x")))
    _login(module.cl)
    expected = chainlit_ui.msm_error_text(MsmApiError("HTTP 404 x"))
    assert _submit(module, {"kind": "change_status", "values": {}}) == {
        "error": "API", "message": expected}

def test_form_submit_without_client_returns_error_dict(app, monkeypatch):
    module, stub = app
    monkeypatch.setattr(deps, "SVC", FormSVC({"pending": PREVIEW}))
    stub.user_session.set("user", _User("admin"))
    assert _submit(module, {"kind": "change_status", "values": {}})["error"] == "NO_CLIENT"
    assert stub.sent_messages == []

def test_form_submit_bad_kind(app, monkeypatch):
    module, stub = app
    svc = FormSVC({"pending": PREVIEW})
    monkeypatch.setattr(deps, "SVC", svc)
    _login(stub)
    assert _submit(module, {"kind": "bogus", "values": {}})["error"] == "BAD_KIND"
    assert svc.calls == []

def test_form_submit_revise_not_found(app, monkeypatch):
    module, stub = app
    monkeypatch.setattr(deps, "SVC", FormSVC(exc=KeyError("a1")))
    _login(stub)
    assert _submit(module, {"kind": "change_status", "values": {}, "action_id": "a1"})["error"] == "NOT_FOUND"

def test_lookup_returns_options_and_empty_on_failure(app, monkeypatch):
    module, stub = app
    monkeypatch.setattr(deps, "SVC", FormSVC())
    act = _Action("lookup", payload={"kind": "departments", "q": "q"})
    assert asyncio.run(module.on_lookup(act)) == []
    _login(stub)
    assert asyncio.run(module.on_lookup(act)) == [{"value": "QA", "label": "QA"}]
    monkeypatch.setattr(deps, "SVC", FormSVC(exc=RuntimeError("x")))
    assert asyncio.run(module.on_lookup(act)) == []

def test_card_edit_button_only_when_editable(app):
    module, stub = app
    asyncio.run(module._post_pending_card({**PREVIEW, "action_id": "z1", "kind": "archive", "params": {}}))
    assert [a.name for a in stub.sent_messages[-1].actions] == ["confirm", "cancel"]

def test_card_without_kind_posts(app):
    module, stub = app
    asyncio.run(module._post_pending_card({"action_id": "z2"}))
    assert [a.name for a in stub.sent_messages[-1].actions] == ["confirm", "cancel"]

def test_edit_opens_form_with_action_id(app, monkeypatch):
    module, stub = app
    monkeypatch.setattr(deps, "SVC", FormSVC())
    _login(stub)
    asyncio.run(module.on_edit(_Action("edit", payload={"action_id": "a1"})))
    el = stub.sent_messages[-1].elements[0]
    assert el.name == "ActionForm" and el.props["action_id"] == "a1"
    assert el.props["initial"]["status"] == "Scrap"

def test_on_stop_calls_service_stop(app, monkeypatch):
    module, stub = app
    svc = StreamSVC()
    monkeypatch.setattr(deps, "SVC", svc)
    stub.user_session.set("user", _User("admin"))
    asyncio.run(module.on_stop())
    assert svc.stopped == ["admin:thread-1"]

def test_suggest_sends_text_as_question(app, monkeypatch):
    module, stub = app
    svc = StreamSVC([DONE])
    monkeypatch.setattr(deps, "SVC", svc)
    _login(stub)
    act = _Action("suggest", payload={"message": "có việc gì bị kẹt không", "label": "Việc bị kẹt"})
    asyncio.run(module.on_suggest(act))
    assert svc.asked == [("admin:thread-1", "có việc gì bị kẹt không")]
    assert stub.sent_messages[0].content == "Việc bị kẹt"
    assert act in _Action.removed

def test_suggest_without_client_keeps_button(app, monkeypatch):
    module, stub = app
    svc = StreamSVC([DONE])
    monkeypatch.setattr(deps, "SVC", svc)
    stub.user_session.set("user", _User("admin"))
    act = _Action("suggest", payload={"message": "x"})
    asyncio.run(module.on_suggest(act))
    assert svc.asked == [] and act not in _Action.removed

def test_closed_step_label_past_tense(app):
    module, stub = app

    async def run():
        ok = await module._open_step("Đang tìm máy")
        await module._close_step(ok, "Xong")
        cut = await module._open_step("Đang xem tổng quan")
        await module._close_step(cut, "Chưa xong")
        return ok, cut

    ok, cut = asyncio.run(run())
    assert ok.name == "Đã tìm máy"
    assert cut.name == "Đang xem tổng quan"

def test_vi_step_status_prefix_empty():
    import json
    vi = json.loads((APPS / ".chainlit" / "translations" / "vi-VN.json").read_text(encoding="utf-8"))
    assert vi["chat"]["messages"]["status"] == {"using": "", "used": ""}
