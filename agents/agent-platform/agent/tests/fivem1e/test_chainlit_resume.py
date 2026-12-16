from chainlit.config import config as cl_config

import chainlit_app


def test_resume_and_logout_callbacks_are_registered():
    assert cl_config.code.on_chat_resume is not None
    assert cl_config.code.on_logout is not None


def test_app_requires_an_authenticated_client():
    assert hasattr(chainlit_app, "require_client")
    assert "đăng nhập lại" in chainlit_app.MSG_NO_CLIENT


import asyncio

import deps


class _FakeMessage:
    sent: list[str] = []

    def __init__(self, content: str = ""):
        self.content = content

    async def send(self):
        _FakeMessage.sent.append(self.content)


def test_require_client_asks_for_login_when_missing(monkeypatch):
    monkeypatch.setattr(chainlit_app, "_uid", lambda: "u")
    monkeypatch.setattr(deps, "CLIENTS_BY_USER", {})
    monkeypatch.setattr(chainlit_app.cl, "Message", _FakeMessage)
    _FakeMessage.sent = []

    result = asyncio.run(chainlit_app.require_client())

    assert result is None
    assert "đăng nhập lại" in _FakeMessage.sent[-1]


def test_require_client_returns_the_session_client(monkeypatch):
    client = object()
    monkeypatch.setattr(chainlit_app, "_uid", lambda: "u")
    monkeypatch.setattr(deps, "CLIENTS_BY_USER", {"u": client})

    assert asyncio.run(chainlit_app.require_client()) is client
