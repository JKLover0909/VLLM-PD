"""Chainlit UI for the MMS read-only agent (no auth, plain thread_id)."""
from __future__ import annotations

import sys
from pathlib import Path

_APPS = Path(__file__).resolve().parent
for _p in (_APPS, _APPS.parents[1]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import chainlit as cl  # noqa: E402

import chat  # noqa: E402
import deps  # noqa: E402
from agent_core.config import paths_for  # noqa: E402
from apps._shared.chainlit_store import build_data_layer  # noqa: E402
from chainlit_ui import starters  # noqa: E402


def _thread_id() -> str:
    session = getattr(getattr(cl, "context", None), "session", None)
    return str(getattr(session, "thread_id", "default") or "default")


@cl.data_layer
async def data_layer():
    """SQLite data layer lưu lịch sử hội thoại (dữ liệu MMS)."""
    return build_data_layer(data_dir=paths_for("mms").data_dir)


@cl.set_starters
async def set_starters():
    """Hiển thị các nút gợi ý mở đầu."""
    return [cl.Starter(label=label, message=message) for label, message in starters()]


@cl.on_chat_start
async def on_chat_start():
    cl.user_session.set("thread_id", _thread_id())


@cl.on_message
async def on_message(message: cl.Message):
    thread_id = cl.user_session.get("thread_id") or _thread_id()
    answer = await chat.handle_message(deps.get_service(), thread_id, message.content or "")
    await cl.Message(content=answer).send()
