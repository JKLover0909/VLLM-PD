"""Trang giao diện Chainlit cho ABNORMAL-AGENT."""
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
from domain.abnormal import config
from domain.abnormal.client import AbnormalClient, AbnormalAuthError, AbnormalApiError
from domain.abnormal.domain import make_direct_url
from domain.abnormal.insight import build_digest, render_markdown
from domain.abnormal.service import ThreadBusy

_FORM_ID_RE = re.compile(r"Q0202-(?:06|07)-\d{8}-\d{4}")

_END = object()


def _uid() -> str:
    user = cl.user_session.get("user")
    return str(getattr(user, "identifier", "") or "viewer")


def _thread_id(uid: str) -> str:
    session_id = getattr(getattr(cl, "context", None), "session", None)
    th_id = getattr(session_id, "thread_id", "default")
    return f"{uid}:{th_id}"


def _feedback_map() -> dict:
    return dict(cl.user_session.get("feedback_map") or {})


def _save_feedback_map(mapping: dict) -> None:
    cl.user_session.set("feedback_map", dict(mapping))


async def get_or_create_client() -> AbnormalClient:
    uid = _uid()
    client = deps.CLIENTS_BY_USER.get(uid)
    if client is None:
        client = AbnormalClient()
        deps.CLIENTS_BY_USER[uid] = client
    return client


# ---------------- Đăng nhập & Data Layer
@cl.password_auth_callback
async def auth_callback(username: str, password: str):
    """Xác thực tài khoản với backend MES tại cổng :1123."""
    try:
        client = AbnormalClient(username=username, password=password)
        info = await cl.make_async(client.signin)()
    except Exception:
        return None
    uid = str(getattr(client, "username", "") or username).strip().lower()
    deps.CLIENTS_BY_USER[uid] = client
    display_name = uid
    if isinstance(info, dict) and "user" in info:
        u_info = info.get("user") or {}
        display_name = u_info.get("fullName") or u_info.get("username") or uid
    return cl.User(identifier=uid, display_name=display_name, metadata={"provider": "mes"})


_DATA_LAYER = None


@cl.data_layer
def data_layer():
    """Tích hợp SQLite data layer lưu trữ lịch sử hội thoại."""
    global _DATA_LAYER
    if _DATA_LAYER is None:
        _DATA_LAYER = build_data_layer(data_dir=config.DATA_DIR)
    return _DATA_LAYER


@cl.set_starters
async def set_starters():
    """Hiển thị các nút gợi ý mở đầu."""
    return [cl.Starter(label=label, message=message) for label, message in starters()]


@cl.on_stop
async def on_stop():
    uid = _uid()
    tid = cl.user_session.get("thread_id") or _thread_id(uid)
    deps.SVC.stop(tid)


@cl.on_chat_start
async def on_chat_start():
    uid = _uid()
    tid = _thread_id(uid)
    cl.user_session.set("thread_id", tid)
    await get_or_create_client()


def _drain(events, loop, queue) -> None:
    def post(item) -> bool:
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except RuntimeError:
            return False
        return True

    try:
        for ev in events:
            if not post(ev):
                return
    except Exception as exc:  # noqa: BLE001
        post({"type": "error", "code": "INTERNAL", "message": str(exc)[:300]})
    finally:
        post(_END)


async def _ask(client, thread_id: str, text: str) -> None:
    try:
        events = deps.SVC.ask_stream(client, thread_id, text)
    except ThreadBusy:
        await cl.Message(content="Câu trước đang xử lý. Vui lòng đợi trả lời xong rồi gửi tiếp.").send()
        return

    loop = asyncio.get_event_loop()
    queue: asyncio.Queue = asyncio.Queue()
    threading.Thread(target=_drain, args=(events, loop, queue), daemon=True).start()

    msg = cl.Message(content="")
    await msg.send()

    answer_text = ""
    message_id = ""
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
                    await msg.stream_token(chunk)
                    await asyncio.sleep(0.02)
                answer_text = text_chunk
                message_id = item.get("message_id") or ""
                tool_calls = item.get("tool_calls") or []
            elif kind == "error":
                error = item
                break
    except asyncio.CancelledError:
        msg.content = (msg.content + "\n\n" + "Đã dừng theo yêu cầu.").strip()
        await msg.update()
        raise

    if error is not None:
        code = error.get("code")
        if code == "CANCELLED":
            msg.content = (msg.content + "\n\n" + "Đã dừng theo yêu cầu.").strip()
        elif code == "LLM_BUSY":
            msg.content = "Hệ thống đang bận (LLM quá tải). Vui lòng thử lại sau ít giây."
        elif code == "MSM_AUTH":
            msg.content = "Phiên đăng nhập MES đã hết hạn. Vui lòng đăng xuất và đăng nhập lại."
        elif code == "MSM_API":
            msg.content = f"Lỗi hệ thống MES: {error.get('message')}"
        else:
            msg.content = f"Lỗi hệ thống: {error.get('message')}"
        await msg.update()
        return

    # Hiển thị các bước gọi tool
    if tool_calls:
        steps = steps_from_tool_calls(tool_calls)
        for s in steps:
            step_obj = cl.Step(name=s["name"])
            step_obj.input = s["args"]
            if s.get("error"):
                step_obj.is_error = True
                step_obj.output = f"Lỗi: {s['error']}"
            else:
                step_obj.output = "Hoàn thành."
            await step_obj.send()

    # Tạo nút mở trực tiếp nếu có mã form
    actions = []
    form_matches = _FORM_ID_RE.findall(answer_text or "")
    if form_matches:
        for fid in sorted(set(form_matches)):
            url = make_direct_url(fid)
            actions.append(
                cl.Action(
                    name="open_form",
                    label=f"Mở {fid} trên Web",
                    value=url,
                    payload={"url": url},
                )
            )

    msg.content = answer_text or "Hệ thống không tìm thấy kết quả phù hợp."
    msg.actions = actions
    await msg.update()
    if message_id:
        mapping = _feedback_map()
        mapping[msg.id] = message_id
        run = getattr(cl.context, "current_run", None)
        if run is not None and getattr(run, "id", None):
            mapping[run.id] = message_id
        _save_feedback_map(mapping)


@cl.on_message
async def on_message(message: cl.Message):
    client = await get_or_create_client()
    uid = _uid()
    tid = cl.user_session.get("thread_id") or _thread_id(uid)
    text = (message.content or "").strip()

    # Xử lý lệnh nhanh: Bản tin sự cố
    if text.lower() in ("/bantin", "bản tin hôm nay", "bản tin sự cố hôm nay"):
        try:
            digest_data = await cl.make_async(build_digest)(client)
            md_text = render_markdown(digest_data)
            await cl.Message(content=md_text).send()
            return
        except Exception as e:
            await cl.Message(content=f"Lỗi tạo bản tin sự cố: {e}").send()
            return

    try:
        await _ask(client, tid, text)
    except AbnormalAuthError:
        await cl.Message(content="Phiên đăng nhập MES đã hết hạn. Vui lòng đăng xuất và đăng nhập lại.").send()
    except AbnormalApiError as e:
        await cl.Message(content=f"Lỗi hệ thống MES: {e}").send()
    except Exception as e:
        await cl.Message(content=f"Lỗi xử lý yêu cầu: {str(e)}").send()


@cl.action_callback("open_form")
async def on_open_form(action: cl.Action):
    url = (action.payload or {}).get("url") or action.value
    await cl.Message(content=f"Liên kết mở báo cáo: [{url}]({url})").send()


@cl.on_feedback
async def on_feedback(feedback) -> None:
    uid = _uid()
    if not uid:
        return
    message_id = _feedback_map().get(getattr(feedback, "forId", None))
    if not message_id:
        return                              # bản tin / thẻ xác nhận không nhận góp ý
    score = 1 if getattr(feedback, "value", None) == 1 else -1
    try:
        await cl.make_async(deps.SVC.feedback)(
            uid, _thread_id(uid), message_id, score, getattr(feedback, "comment", None))
    except KeyError:
        return
