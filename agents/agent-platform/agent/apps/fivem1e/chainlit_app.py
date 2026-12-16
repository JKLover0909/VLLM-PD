"""Chainlit page for the 5M1E Agent."""
from __future__ import annotations

import asyncio
import re
import sys
import threading
from pathlib import Path

_APPS = Path(__file__).resolve().parent
for _p in (_APPS, _APPS.parents[1]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import chainlit as cl
import deps
from apps._shared.chainlit_store import build_data_layer
from chainlit_ui import starters, steps_from_tool_calls
from domain.fivem1e import config
from domain.fivem1e.client import Fivem1eApiError, Fivem1eAuthError, Fivem1eClient
from domain.fivem1e.service import ThreadBusy

_END = object()

MSG_NO_CLIENT = (
    "Phiên đăng nhập 5M1E không còn (máy chủ vừa khởi động lại hoặc phiên đã hết hạn). "
    "Vui lòng đăng xuất rồi đăng nhập lại."
)
MSG_BUSY = "Câu trước đang xử lý. Vui lòng đợi trả lời xong rồi gửi tiếp."
MSG_LLM_BUSY = "Hệ thống đang bận (LLM quá tải). Vui lòng thử lại sau ít giây."
MSG_AUTH = "Phiên đăng nhập 5M1E đã hết hạn. Vui lòng đăng xuất và đăng nhập lại."


def _uid() -> str:
    user = cl.user_session.get("user")
    return str(getattr(user, "identifier", "") or "viewer")


def _thread_id(uid: str) -> str:
    session = getattr(getattr(cl, "context", None), "session", None)
    thread = getattr(session, "thread_id", "default")
    return f"{uid}:{thread}"


async def require_client() -> Fivem1eClient | None:
    """Return this user's signed-in client, or tell the user to sign in again.

    Never creates a passwordless client: doing so turns every resumed old chat into
    a confusing "session expired" answer from the tools.
    """
    uid = _uid()
    client = deps.CLIENTS_BY_USER.get(uid) if uid else None
    if client is None:
        await cl.Message(content=MSG_NO_CLIENT).send()
        return None
    return client


async def _notice_later(text: str) -> None:
    """Send after Chainlit has painted the resumed history."""
    await asyncio.sleep(1.0)
    await cl.Message(content=text).send()


def _logout_username(request) -> str:
    try:
        from chainlit.auth.cookie import get_token_from_cookies
        from chainlit.auth.jwt import decode_jwt

        cookies = getattr(request, "cookies", None) or {}
        token = get_token_from_cookies(cookies)
        if not token:
            return ""
        return str(decode_jwt(token).identifier or "").strip().lower()
    except Exception:  # noqa: BLE001
        return ""


@cl.password_auth_callback
async def auth_callback(username: str, password: str):
    """Authenticate against the 5M1E backend; only the JWT is kept for the session."""
    try:
        client = Fivem1eClient(username=username, password=password)
        await cl.make_async(client.signin)()
    except Exception:  # noqa: BLE001
        return None
    uid = str(client.username or username).strip().lower()
    deps.CLIENTS_BY_USER[uid] = client
    return cl.User(identifier=uid, display_name=client.username or uid, metadata={"provider": "5m1e"})


_DATA_LAYER = None


@cl.data_layer
def data_layer():
    global _DATA_LAYER
    if _DATA_LAYER is None:
        _DATA_LAYER = build_data_layer(data_dir=config.DATA_DIR)
    return _DATA_LAYER


@cl.set_starters
async def set_starters():
    return [cl.Starter(label=label, message=message) for label, message in starters()]


@cl.on_stop
async def on_stop():
    uid = _uid()
    tid = cl.user_session.get("thread_id") or _thread_id(uid)
    deps.SVC.stop(tid)


@cl.on_chat_start
async def on_chat_start():
    uid = _uid()
    cl.user_session.set("thread_id", _thread_id(uid))
    await require_client()


@cl.on_chat_resume
async def on_chat_resume(thread) -> None:
    """Restore session state for an old thread.

    Chainlit does not call ``on_chat_start`` when resuming. Without this hook the
    page shows the old messages but the 5M1E client is never checked, so the next
    question silently fails. Restoring ``thread_id`` is needed too.
    """
    uid = _uid()
    if uid:
        cl.user_session.set("thread_id", _thread_id(uid))
    if not uid or deps.CLIENTS_BY_USER.get(uid) is None:
        asyncio.create_task(_notice_later(MSG_NO_CLIENT))


@cl.on_logout
async def on_logout(request, response) -> None:
    uid = _logout_username(request)
    if uid:
        deps.CLIENTS_BY_USER.pop(uid, None)


def _drain(events, loop, queue) -> None:
    def post(item) -> bool:
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except RuntimeError:
            return False
        return True

    try:
        for event in events:
            if not post(event):
                return
    except Exception as exc:  # noqa: BLE001
        post({"type": "error", "code": "INTERNAL", "message": str(exc)[:300]})
    finally:
        post(_END)


async def _ask(client: Fivem1eClient, thread_id: str, text: str) -> None:
    try:
        events = deps.SVC.ask_stream(client, thread_id, text)
    except ThreadBusy:
        await cl.Message(content=MSG_BUSY).send()
        return

    loop = asyncio.get_event_loop()
    queue: asyncio.Queue = asyncio.Queue()
    threading.Thread(target=_drain, args=(events, loop, queue), daemon=True).start()

    message = cl.Message(content="")
    await message.send()

    answer_text = ""
    tool_calls: list = []
    error = None

    try:
        while True:
            item = await queue.get()
            if item is _END:
                break
            kind = item.get("type")
            if kind == "answer":
                text_chunk = item.get("text") or ""
                chunks = re.findall(r".{1,40}(?:\s+|$)", text_chunk, re.S) or [text_chunk]
                for chunk in chunks:
                    await message.stream_token(chunk)
                    await asyncio.sleep(0.02)
                answer_text = text_chunk
                tool_calls = item.get("tool_calls") or []
            elif kind == "error":
                error = item
                break
    except asyncio.CancelledError:
        message.content = (message.content + "\n\n" + "Đã dừng theo yêu cầu.").strip()
        await message.update()
        raise

    if error is not None:
        code = error.get("code")
        if code == "CANCELLED":
            message.content = (message.content + "\n\n" + "Đã dừng theo yêu cầu.").strip()
        elif code == "LLM_BUSY":
            message.content = MSG_LLM_BUSY
        elif code == "AUTH":
            message.content = MSG_AUTH
        elif code == "API":
            message.content = f"Lỗi hệ thống 5M1E: {error.get('message')}"
        elif code == "THREAD_BUSY":
            message.content = MSG_BUSY
        else:
            message.content = f"Lỗi hệ thống: {error.get('message')}"
        await message.update()
        return

    if tool_calls:
        for step in steps_from_tool_calls(tool_calls):
            step_obj = cl.Step(name=step["name"])
            step_obj.input = step["args"]
            if step.get("error"):
                step_obj.is_error = True
                step_obj.output = f"Lỗi: {step['error']}"
            else:
                step_obj.output = "Hoàn thành."
            await step_obj.send()

    message.content = answer_text or "Không tìm thấy kết quả phù hợp."
    await message.update()


@cl.on_message
async def on_message(message: cl.Message):
    client = await require_client()
    if client is None:
        return
    uid = _uid()
    thread_id = cl.user_session.get("thread_id") or _thread_id(uid)
    text = (message.content or "").strip()

    try:
        await _ask(client, thread_id, text)
    except Fivem1eAuthError:
        await cl.Message(content=MSG_AUTH).send()
    except Fivem1eApiError as exc:
        await cl.Message(content=f"Lỗi hệ thống 5M1E: {exc}").send()
    except Exception as exc:  # noqa: BLE001
        await cl.Message(content=f"Lỗi xử lý yêu cầu: {exc}").send()
