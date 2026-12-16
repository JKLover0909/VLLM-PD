"""Trang dùng thử Chainlit (mount tại `/chat`) — US1 + US2.

Quy tắc bí mật: `cl.user_session` được Chainlit lưu vào metadata của thread nên
CHỈ chứa khoá (`thread_id`, `cards`, `feedback_map`), không chứa client/JWT/mật khẩu.
MsmClient sống trong `deps.CLIENTS_BY_USER` (bộ nhớ tiến trình).
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import re
import sys
import threading
from pathlib import Path

_APPS = Path(__file__).resolve().parent
for _p in (_APPS, _APPS.parents[1]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import chainlit as cl  # noqa: E402
import chainlit_ui  # noqa: E402

import deps  # noqa: E402 — dùng deps.SVC/deps.CLIENTS_BY_USER lúc gọi (test monkeypatch được)
import form_props  # noqa: E402
from apps._shared.chainlit_store import build_data_layer  # noqa: E402
from chainlit_ui import (INCOMPLETE, STATUS_TEXT, STEP_ERROR, STOPPED, card_markdown, msm_error_text, next_suggestions,
                         result_markdown, starters, steps_from_tool_calls, stream_error_text,
                         validate_upload, view_csv, view_markdown)  # noqa: E402
from domain.msm import config, rules as domain, forms  # noqa: E402
from domain.msm.client import MsmApiError, MsmAuthError, MsmClient  # noqa: E402
from domain.msm.insight import digest  # noqa: E402
from domain.msm.llm import LLMBusy  # noqa: E402
from domain.msm.service import ThreadBusy  # noqa: E402
from domain.msm.trace import log  # noqa: E402

MSG_NO_CLIENT = ("Phiên MSM không còn (máy chủ vừa khởi động lại hoặc phiên hết hạn). "
                 "Vui lòng đăng xuất rồi đăng nhập lại.")
MSG_BUSY = "Câu trước đang xử lý. Vui lòng đợi trả lời xong rồi gửi tiếp."
MSG_LLM_BUSY = "Hệ thống đang bận (LLM quá tải). Vui lòng thử lại sau ít giây."
MSG_AUTH = "Phiên MSM đã hết hạn. Vui lòng đăng xuất rồi đăng nhập lại."
MSG_INFLIGHT = ("Thao tác {summary} đang thực hiện dở khi máy chủ dừng — "
                "kiểm tra trên web MSM trước khi làm lại.")


# ---------------- nhận diện phiên
def _uid() -> str:
    user = cl.user_session.get("user")
    return str(getattr(user, "identifier", "") or "")


def _thread_id(uid: str) -> str:
    """Luôn ghép từ session Chainlit, KHÔNG lấy thread_id trong payload của action."""
    return f"{uid}:{cl.context.session.thread_id}"


async def require_client() -> MsmClient | None:
    """MSM client của chính người dùng; thiếu (server restart) → nhắn và trả None."""
    uid = _uid()
    if not uid:
        await cl.Message(content=MSG_NO_CLIENT).send()
        return None
    client = deps.CLIENTS_BY_USER.get(uid)
    if client is None:
        await cl.Message(content=MSG_NO_CLIENT).send()
        return None
    return client


async def _notice_later(text: str) -> None:
    """Nhắn SAU khi Chainlit đã vẽ lại lịch sử (on_chat_resume thay payload lịch sử)."""
    await asyncio.sleep(1.0)
    await cl.Message(content=text).send()


def _cards() -> dict:
    return dict(cl.user_session.get("cards") or {})


def _save_cards(cards: dict) -> None:
    cl.user_session.set("cards", dict(cards))


def _feedback_map() -> dict:
    return dict(cl.user_session.get("feedback_map") or {})


def _save_feedback_map(mapping: dict) -> None:
    cl.user_session.set("feedback_map", dict(mapping))


def _actions(action_id: str, editable: bool = False) -> list:
    actions = [
        cl.Action(name="confirm", payload={"action_id": action_id}, label="Xác nhận"),
        cl.Action(name="cancel", payload={"action_id": action_id}, label="Huỷ"),
    ]
    if editable:
        actions.append(cl.Action(name="edit", payload={"action_id": action_id}, label="Sửa"))
    return actions

def _editable(preview) -> bool:
    try:
        return bool(preview.get("kind")) and form_props.build_for_card(preview) is not None
    except (KeyError, TypeError, ValueError):
        return False


async def _post_pending_card(preview: dict) -> str | None:
    action_id = str((preview or {}).get("action_id") or "")
    if not action_id:
        return None
    msg = cl.Message(content=card_markdown(preview), actions=_actions(action_id, editable=_editable(preview)))
    await msg.send()
    cards = _cards()
    cards[action_id] = msg.id
    _save_cards(cards)
    return msg.id


async def _resend_actions(action_id: str) -> None:
    """Gắn lại hai nút vào đúng thẻ cũ (API/ThreadBusy/LLMBusy/MsmAuthError → bấm lại)."""
    card_id = _cards().get(action_id)
    if card_id:
        for action in _actions(action_id):
            await action.send(for_id=card_id)
        return
    # Không còn id thẻ (vd tạo qua API rồi mở ở đây) → gửi thẻ mới để vẫn bấm được.
    msg = cl.Message(content="Thẻ xác nhận vẫn còn hiệu lực — bấm lại sau khi hệ thống ổn định.",
                     actions=_actions(action_id))
    await msg.send()
    cards = _cards()
    cards[action_id] = msg.id
    _save_cards(cards)


# ---------------- đăng nhập / data layer / starters
@cl.password_auth_callback
async def auth_callback(username: str, password: str):
    try:
        client = MsmClient(username, password)
        info = await cl.make_async(client.signin)()     # signin blocking → không chặn event loop
    except Exception:  # noqa: BLE001 — sai mật khẩu/MSM lỗi đều không tạo phiên
        return None
    uid = str(client.username or username).strip().lower()
    client.username = uid                       # "Admin"/"admin" là một người
    deps.CLIENTS_BY_USER[uid] = client
    return cl.User(identifier=uid, display_name=(info or {}).get("fullName") or uid,
                   metadata={"provider": "msm"})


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


@cl.on_chat_start
async def on_chat_start() -> None:
    # KHÔNG gửi tin: Chainlit chỉ hiện starters khi thread chưa có tin nhắn.
    uid = _uid()
    if uid:
        cl.user_session.set("thread_id", _thread_id(uid))
    if cl.user_session.get("cards") is None:
        _save_cards({})
    if cl.user_session.get("feedback_map") is None:
        _save_feedback_map({})
    await require_client()


# ---------------- gửi tin
async def _element_bytes(element) -> tuple[str, str, bytes]:
    name = str(getattr(element, "name", None) or "file")
    mime = str(getattr(element, "mime", None) or "")
    data = getattr(element, "content", None)
    if data is None:
        path = getattr(element, "path", None)
        if path:
            p = Path(str(path))
            if p.exists():
                data = await cl.make_async(p.read_bytes)()   # đọc file blocking → threadpool
    if isinstance(data, str):
        data = data.encode()
    return name, mime, data or b""


async def _handle_uploads(client, thread_id: str, elements) -> bool:
    """Upload các file hợp lệ; trả False khi có ít nhất một file bị từ chối."""
    errors: list[str] = []
    accepted = 0
    for element in elements or []:
        name, mime, data = await _element_bytes(element)
        problem = validate_upload(name, mime, len(data))
        if problem:
            errors.append(f"**{name}:** {problem}")
            continue
        url = await cl.make_async(client.upload)(name, data, mime or "application/octet-stream")
        await cl.make_async(deps.SVC.add_upload)(client, thread_id, name, url, data, mime)
        accepted += 1
    if errors:
        await cl.Message(content="File không được gửi đi:\n\n" + "\n\n".join(errors)).send()
    return accepted > 0 or not errors


async def _ask(client, thread_id: str, text: str) -> None:
    # ui_action: widget-only
    events = await cl.make_async(deps.SVC.ask_stream)(client, thread_id, text)
    answer = cl.Message(content="")
    loop = asyncio.get_running_loop()
    queue = asyncio.Queue()
    threading.Thread(target=_drain, args=(events, loop, queue), daemon=True).start()
    open_status: dict[str, object] = {}
    open_tools: dict[str, list] = {}
    result = error = None
    saw_tool = False
    try:
        while True:
            item = await queue.get()
            if item is _END:
                break
            if error is not None:
                continue
            kind = item.get("type")
            if kind in STATUS_TEXT:
                if kind not in open_status:
                    open_status[kind] = await _open_step(STATUS_TEXT[kind])
            elif kind == "tool_start":
                for step in open_status.values():
                    await _close_step(step, "")
                open_status.clear()
                saw_tool = True
                open_tools.setdefault(item["tool"], []).append(await _open_step(item["label"]))
            elif kind == "tool_end":
                steps = open_tools.get(item["tool"])
                if steps:
                    code = item.get("error")
                    await _close_step(steps.pop(0), STEP_ERROR.get(code, "Lỗi") if code else "Xong",
                                      bool(code))
            elif kind == "answer":
                for step in open_status.values():
                    await _close_step(step, "")
                open_status.clear()
                text = item["text"]
                chunks = re.findall(r".{1,40}(?:\s+|$)", text, re.S) or [text]
                for chunk in chunks:
                    await answer.stream_token(chunk)
                    await asyncio.sleep(0.02)
            elif kind == "error":
                error = item
            elif kind == "done":
                result = item["result"]
    except asyncio.CancelledError:
        for step in open_status.values():
            await _close_step(step, "Chưa xong")
        for steps in open_tools.values():
            for step in steps:
                await _close_step(step, "Chưa xong")
        answer.content = (answer.content + "\n\n" + STOPPED).strip()
        await answer.send()
        raise

    for step in open_status.values():
        await _close_step(step, "")
    for steps in open_tools.values():
        for step in steps:
            await _close_step(step, "Xong" if result is not None else "Chưa xong")

    if result is not None:
        if not saw_tool:
            for info in steps_from_tool_calls(result.get("tool_calls")):
                step = await _open_step(info["name"])
                code = info["error"]
                await _close_step(step, STEP_ERROR.get(code, "Lỗi") if code else "Xong", bool(code))
        answer.content = result.get("answer") or ""
        answer.metadata = {"message_id": result.get("message_id") or ""}
        for view in result.get("views") or []:
            answer.content += "\n\n" + view_markdown(view)
            file_info = view_csv(view)
            if file_info is not None:
                name, path = file_info
                answer.elements.append(cl.File(name=name, path=path, display="inline"))
        for form in result.get("forms") or []:
            answer.elements.append(cl.CustomElement(name="ActionForm", props=form_props.build(form), display="inline"))
        answer.actions = _suggest_actions(result)
        await answer.send()
        message_id = result.get("message_id")
        if message_id:
            mapping = _feedback_map()
            mapping[answer.id] = message_id
            run = getattr(cl.context, "current_run", None)
            if run is not None and getattr(run, "id", None):
                mapping[run.id] = message_id
            _save_feedback_map(mapping)
        for preview in result.get("pending") or []:
            await _post_pending_card(preview)
    elif error is not None:
        if answer.content:
            await answer.send()
        await cl.Message(content=stream_error_text(error)).send()
    else:
        answer.content = (answer.content + "\n\n" + INCOMPLETE).strip()
        await answer.send()

_END = object()

def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None).isoformat() + "Z"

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
        log("chainlit.stream_drain", error=repr(exc)[:300])
        post({"type": "error", "code": "INTERNAL", "message": ""})
    finally:
        post(_END)

async def _open_step(name: str) -> "cl.Step":
    step = cl.Step(name=name, type="tool")
    step.start = _now()
    run = getattr(cl.context, "current_step", None)
    if run is not None:
        step.parent_id = run.id
    await step.send()
    return step

async def _close_step(step, output: str, error: bool = False) -> None:
    # Nhãn bước "Đang …" khi chạy; xong bình thường → "Đã …" (bản dịch vi-VN bỏ tiền tố Using/Used).
    if output != "Chưa xong" and step.name.startswith("Đang "):
        step.name = "Đã " + step.name[len("Đang "):]
    step.output = output
    step.end = _now()
    step.is_error = error
    await step.update()

def _suggest_actions(out: dict) -> list:
    return [cl.Action(name="suggest", payload={"message": msg, "label": label}, label=label)
            for label, msg in next_suggestions(out)]

async def _handle_text(client, thread_id: str, text: str) -> None:
    if text == "/bantin":
        try:
            data = await cl.make_async(digest.build_digest)(client)
        except MsmAuthError:
            await cl.Message(content=MSG_AUTH).send()
            return
        except MsmApiError as exc:
            await cl.Message(content=msm_error_text(exc)).send()
            return
        await cl.Message(content=digest.render_markdown(data)).send()
        return
    try:
        await _ask(client, thread_id, text)
    except ThreadBusy:
        await cl.Message(content=MSG_BUSY).send()
    except LLMBusy:
        await cl.Message(content=MSG_LLM_BUSY).send()
    except MsmAuthError:
        await cl.Message(content=MSG_AUTH).send()
    except MsmApiError as exc:
        await cl.Message(content=msm_error_text(exc)).send()


@cl.on_message
async def on_message(message) -> None:
    client = await require_client()
    if client is None:
        return
    uid = _uid()
    thread_id = _thread_id(uid)

    elements = getattr(message, "elements", None) or []
    if elements:
        try:
            ok = await _handle_uploads(client, thread_id, elements)
        except ThreadBusy:
            await cl.Message(content=MSG_BUSY).send()
            return
        except MsmAuthError:
            await cl.Message(content=MSG_AUTH).send()
            return
        except MsmApiError as exc:
            await cl.Message(content=msm_error_text(exc)).send()
            return
        except Exception as exc:  # noqa: BLE001 — timeout mạng/Chainlit: báo tiếng Việt, không ném ra UI
            log("upload.unexpected", error=repr(exc)[:300])
            await cl.Message(content="Không tải được file lên. Vui lòng thử lại.").send()
            return
        if not ok and not str(getattr(message, "content", "") or "").strip():
            return

    text = str(getattr(message, "content", "") or "").strip()
    await _handle_text(client, thread_id, text)


# ---------------- xác nhận / huỷ
async def _handle_decision(action, confirm: bool) -> None:
    client = await require_client()
    if client is None:
        return                                  # giữ nút để bấm lại sau khi đăng nhập lại
    await action.remove()                       # gỡ nút NGAY, chống bấm lặp trên giao diện
    action_id = str((getattr(action, "payload", None) or {}).get("action_id") or "")
    if not action_id:
        return
    uid = _uid()
    thread_id = _thread_id(uid)                 # payload.thread_id (nếu có) bị bỏ qua

    try:
        if confirm:
            out = await cl.make_async(deps.SVC.confirm)(client, thread_id, action_id)
        else:
            ok = await cl.make_async(deps.SVC.cancel)(client, thread_id, action_id)
            out = {"answer": "", "result": {"ok": bool(ok)}}
    except ThreadBusy:
        # Lần bấm đầu đang chạy sẽ tự vẽ kết quả → không gắn lại nút (tránh bấm đúp).
        await cl.Message(content=MSG_BUSY).send()
        return
    except LLMBusy:
        await cl.Message(content=MSG_LLM_BUSY).send()
        await _resend_actions(action_id)
        return
    except MsmAuthError:
        await cl.Message(content=MSG_AUTH).send()
        await _resend_actions(action_id)
        return
    except MsmApiError as exc:
        await cl.Message(content=msm_error_text(exc)).send()
        await _resend_actions(action_id)
        return
    except Exception as exc:  # noqa: BLE001 — nút đã gỡ: phải nhắn + gắn lại thẻ, không ném ra UI
        log("decision.unexpected", id=action_id, error=repr(exc)[:300])
        await cl.Message(content="Lỗi không mong đợi. Thẻ vẫn còn — thử lại sau.").send()
        await _resend_actions(action_id)
        return

    if out is None:
        await cl.Message(content="Thao tác không tồn tại hoặc đã được xử lý rồi.").send()
        return

    result = out.get("result") or {}
    error = result.get("error")
    if error == "API":
        await cl.Message(content=result_markdown(result)).send()
        await _resend_actions(action_id)
        return
    if error == "CHANGED":
        await cl.Message(content=result_markdown(result)).send()
        if result.get("pending"):
            await _post_pending_card(result["pending"])
        return

    text = result_markdown(result) if result else (out.get("answer") or "")
    if not confirm and result.get("ok"):
        text = "Đã huỷ thao tác — không có gì được ghi."
    await cl.Message(content=text).send()


@cl.action_callback("confirm")
async def on_confirm(action) -> None:
    await _handle_decision(action, confirm=True)


@cl.action_callback("cancel")
async def on_cancel(action) -> None:
    await _handle_decision(action, confirm=False)


def _session_client():
    uid = _uid()
    return uid, deps.CLIENTS_BY_USER.get(uid) if uid else None


@cl.action_callback("form_submit")
async def on_form_submit(action) -> dict:
    p = action.payload or {}
    kind = str(p.get("kind") or "")
    values = p.get("values") if isinstance(p.get("values"), dict) else {}
    action_id = str(p.get("action_id") or "")
    uid, client = _session_client()
    if client is None:
        return {"error": "NO_CLIENT", "message": MSG_NO_CLIENT}
    if not action_id and kind not in forms.FORM_KINDS:
        return {"error": "BAD_KIND", "message": "Loại form không hợp lệ."}
    tid = _thread_id(uid)
    try:
        if action_id:
            res = await cl.make_async(deps.SVC.revise)(client, tid, action_id, values)
        else:
            res = await cl.make_async(deps.SVC.propose)(client, tid, kind, values)
    except ThreadBusy:
        return {"error": "BUSY", "message": MSG_BUSY}
    except MsmAuthError:
        return {"error": "MSM_AUTH", "message": MSG_AUTH}
    except MsmApiError as exc:
        return {"error": "API", "message": msm_error_text(exc)}
    except KeyError:
        return {"error": "NOT_FOUND", "message": "Thẻ không còn (đã xác nhận, huỷ hoặc hết hạn)."}
    except ValueError:
        return {"error": "BAD_KIND", "message": "Loại form không hợp lệ."}
    except Exception as exc:  # noqa: BLE001
        log("form.unexpected", error=repr(exc)[:300])
        return {"error": "INTERNAL", "message": "Lỗi hệ thống, vui lòng thử lại."}
    if res.get("pending"):
        try:
            await _post_pending_card(res["pending"])
        except Exception as exc:  # noqa: BLE001
            log("form.card_post_failed", error=repr(exc)[:300])
    return res


@cl.action_callback("lookup")
async def on_lookup(action) -> list:
    p = action.payload or {}
    uid, client = _session_client()
    if client is None:
        return []
    try:
        return await cl.make_async(deps.SVC.lookup)(client, _thread_id(uid),
                                                    str(p.get("kind") or ""), str(p.get("q") or ""))
    except Exception:
        return []


@cl.action_callback("edit")
async def on_edit(action) -> None:
    action_id = str((action.payload or {}).get("action_id") or "")
    if not action_id:
        return
    client = await require_client()
    if client is None:
        return
    pending = await cl.make_async(deps.SVC.pending)(_thread_id(_uid()))
    preview = next((p for p in pending or [] if p.get("action_id") == action_id), None)
    if preview is None:
        await cl.Message(content="Thẻ không còn (đã xác nhận, huỷ hoặc hết hạn).").send()
        return
    try:
        props = form_props.build_for_card(preview)
    except (KeyError, TypeError, ValueError):
        props = None
    if props is None:
        await cl.Message(content="Thao tác này không sửa bằng form.").send()
        return
    await cl.Message(content="Sửa thẻ rồi bấm Cập nhật thẻ. Thẻ cũ chỉ bị thay khi thẻ mới hợp lệ.",
                     elements=[cl.CustomElement(name="ActionForm", props=props, display="inline")]).send()


@cl.on_stop
async def on_stop() -> None:
    uid = _uid()
    if uid:
        deps.SVC.stop(_thread_id(uid))


@cl.action_callback("suggest")
async def on_suggest(action) -> None:
    payload = action.payload or {}
    text = str(payload.get("message") or "").strip()
    if not text:
        return
    client = await require_client()
    if client is None:
        return
    label = str(payload.get("label") or text)
    await cl.Message(content=label, type="user_message").send()
    await action.remove()
    emitter = getattr(cl.context, "emitter", None)
    if emitter:
        await emitter.task_start()
    try:
        await _handle_text(client, _thread_id(_uid()), text)
    finally:
        if emitter:
            await emitter.task_end()


# ---------------- resume / feedback
def _thread_metadata(thread) -> dict:
    meta = (thread or {}).get("metadata")
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except json.JSONDecodeError:
            return {}
    return meta if isinstance(meta, dict) else {}


def _card_still_valid(preview: dict) -> bool:
    try:
        return dt.datetime.fromisoformat(str(preview.get("expires_at"))) > domain.now()
    except (TypeError, ValueError):
        return True                              # thiếu/sai hạn → để service quyết định khi bấm


@cl.on_chat_resume
async def on_chat_resume(thread) -> None:
    # KHÔNG gửi tin mới: Chainlit thay bằng payload lịch sử ngay sau callback này.
    meta = _thread_metadata(thread)
    uid = _uid()
    if uid:
        cl.user_session.set("thread_id", _thread_id(uid))
    cards = cl.user_session.get("cards") or meta.get("cards") or {}
    feedback_map = cl.user_session.get("feedback_map") or meta.get("feedback_map") or {}
    _save_cards(cards)
    _save_feedback_map(feedback_map)

    # Thẻ chờ đọc từ checkpointer, KHÔNG cần client → luôn gắn lại nút trước khi kiểm client.
    thread_id = _thread_id(uid)
    try:
        pending = await cl.make_async(deps.SVC.pending)(thread_id)
    except Exception:  # noqa: BLE001 — lỗi đọc state không được chặn resume
        pending = []
    for preview in pending or []:
        if not _card_still_valid(preview):
            continue                             # thẻ đã hết hạn: không mở lại nút
        action_id = str(preview.get("action_id") or "")
        card_id = _cards().get(action_id)
        if card_id:
            for action in _actions(action_id):
                await action.send(for_id=card_id)
        else:
            await _post_pending_card(preview)

    # Thẻ đang ghi dở (inflight) KHÔNG bao giờ được đưa lại vào pending → chỉ cảnh báo.
    get_thread = getattr(deps.SVC, "get_thread", None)
    if get_thread is not None:
        try:
            state = await cl.make_async(get_thread)(thread_id)
            inflight = state.get("inflight") or []
        except Exception:  # noqa: BLE001 — lỗi đọc state không được chặn resume
            inflight = []
        for preview in inflight:
            summary = str(preview.get("summary") or preview.get("action_id") or "")
            asyncio.create_task(_notice_later(MSG_INFLIGHT.format(summary=summary)))

    if not uid or deps.CLIENTS_BY_USER.get(uid) is None:
        asyncio.create_task(_notice_later(MSG_NO_CLIENT))


def _logout_username(request) -> str:
    """Username từ cookie Chainlit (best-effort); không đọc được thì bỏ qua."""
    try:
        from chainlit.auth.cookie import get_token_from_cookies
        from chainlit.auth.jwt import decode_jwt

        cookies = getattr(request, "cookies", None) or {}
        token = get_token_from_cookies(cookies)
        if not token:
            return ""
        return str(decode_jwt(token).identifier or "").strip().lower()
    except Exception:  # noqa: BLE001 — cookie hỏng/không có: không chặn logout
        return ""


@cl.on_logout
async def on_logout(request, response) -> None:
    uid = _logout_username(request)
    if uid:
        deps.CLIENTS_BY_USER.pop(uid, None)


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
