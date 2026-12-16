"""Các nút graph — port nguyên thứ tự Agent.ask/_run/confirm."""
from __future__ import annotations

import datetime as dt
import json
import uuid

from langgraph.runtime import Runtime

from agent_core.planning.nodes import make_decompose_node
from agent_core.planning.todo import (all_terminal, apply_read_results, attribute_pending,
                                      from_records, render_pending, to_records)
from agent_core.routing import CallSpec, cap_round, exchange
from .. import config, rules
from .. import context as cx
from ..prompts import SYSTEM
from ..tools import ORDER, SCHEMAS, WRITE_TOOLS, toolbox, ui
from ..tools.selection import NAV_INTENT_RE, resolve_nav_target, select_tools
from ..trace import log
from ..guards import (llm_result, CERT_WRITE, FAKE_FALLBACK, FAKE_FALLBACK_GENERIC, FALLBACK_HISTORY, NUDGE, call_tool, compact,
                     context_user_msg, fake_action, fix_claim, fix_ui_claim, has_coreference_marker, should_nudge, memory_line, nudge_message,
                     sanitize_screen_param,
                     should_fallback_create_form, should_fallback_update_form, should_fallback_calib_form,
                     should_fallback_judge_form, start_turn, strip_screen_prefix, info_request_tcs, digest_tcs)
from .docs import doc_grounding
from .state import Ctx, State, dump_tb
from ..tools.views import extract_view, tool_message
from ..forms import extract_form
from .. import streaming
from ..client import MsmAuthError
from ..tools import lookup
from ..workflows import READ_WHITELIST, plan_workflow
from ..planner import SPEC



def _call_record(name: str, args: dict, out) -> dict:
    """Một dòng `calls`: tool, tham số, lỗi + (002) bảng hiển thị và form nếu tool trả."""
    rec = {"tool": name, "args": args, "error": out.get("error") if isinstance(out, dict) else None}
    if isinstance(out, dict):
        if out.get("clarify"):
            rec["clarify"] = out["clarify"]
        if out.get("resolved"):
            rec["resolved"] = out["resolved"]
            real = (out["resolved"] or {}).get("to")
            if real:
                rec["args"] = {**args, "machine_id": real}
        if out.get("nav"):
            rec["nav"] = out["nav"]
        if out.get("ui_action"):
            rec["ui_action"] = out["ui_action"]
        if out.get("_artifact"):
            rec["artifact"] = out["_artifact"]
        if out.get("_pill_targets"):
            rec["pill_targets"] = out["_pill_targets"]
    view, form = extract_view(out), extract_form(name, out)
    if view is not None:
        rec["view"] = view
    if form is not None:
        rec["form"] = form
    ents = cx.entities_from_output(name, out)
    if ents:
        rec["entities"] = ents
    return rec

def _system(tb) -> dict:
    return {"role": "system", "content": SYSTEM.format(today=rules.now().strftime("%d/%m/%Y"),
                                                       user=tb.c.username)}


def _reset_turn() -> dict:
    return {"text": "", "linked": [], "raw_linked": [], "allow_context": False,
            "msgs": [], "tools_mode": "all", "step": 0, "calls": [],
            "pending_ids": [], "answer": "", "nudge_text": "", "retried": False, "result": None,
            "message_id": "", "reads": None, "workflow": [], "plan_ran": False, "plan_calls": 0,
            "doc_grounded": False, "has_docs": False, "fallback": False,
            "targets": [], "coref_ask": "", "used_active": False, "resolution_ids": [],
            "selected_tools": None, "nav": None, "ui_action": None, "pills": [], "steps": []}


def _raw_user_text(state: State) -> str:
    raw = (state.get("input") or {}).get("text")
    if raw is not None:
        return str(raw)
    return strip_screen_prefix(state.get("text") or "")


def context(state: State, runtime: Runtime[Ctx]) -> dict:
    tb = runtime.context.tb
    inp = state.get("input") or {}
    text = inp.get("text") or ""
    raw = text
    entities = list(state.get("entities") or [])
    chat_entities = list(state.get("chat_entities") or [])
    machine_id = sanitize_screen_param(inp.get("machine_id"))
    page = sanitize_screen_param(inp.get("page"))
    prev_screen = state.get("screen_entity")
    if prev_screen and prev_screen != machine_id and prev_screen not in chat_entities:
        entities = [e for e in entities if e != prev_screen]
    if machine_id:
        text = f"[Màn hình hiện tại: {page or '?'} — máy đang mở: {machine_id}]\n{text}"
        entities = cx.merge_entities(entities, [machine_id])
        screen_entity = machine_id
    elif page:
        text = f"[Màn hình hiện tại: {page}]\n{text}"
        screen_entity = None
    else:
        screen_entity = None
    try:
        linked = tb.link_entities(text)
    except Exception:  # noqa: BLE001 — không để entity linking làm hỏng lượt hỏi
        linked = []
    try:
        raw_linked = tb.link_entities(raw)
    except Exception:  # noqa: BLE001
        raw_linked = []
    if linked:
        entities = cx.merge_entities(entities, linked)
        log("entity.link", ids=linked)
    if raw_linked:
        chat_entities = cx.merge_entities(chat_entities, raw_linked)
    widget_cmd = bool(ui.ui_intent(raw))
    res = cx.resolve_turn(raw, linked, entities, list(state.get("active_set") or []), machine_id,
                          state.get("pending_intent") or "")
    targets = [] if widget_cmd else cx.turn_targets(res, raw)
    allow_context = (not widget_cmd) and bool(targets or res.derived or res.carried_intent)
    start_turn(tb, text, targets)
    user_msg = context_user_msg(text, linked, entities, allow_context=allow_context)
    hint = "" if widget_cmd else cx.context_hint(res)
    if hint:
        user_msg += "\n" + hint
    tb.tick_uploads()
    used_active = False if widget_cmd else (res.marker in ("count", "all", "ordinal", "fallback") and (res.derived or res.unresolved))
    return {**_reset_turn(), "text": text, "linked": linked, "raw_linked": raw_linked,
            "allow_context": allow_context, "entities": entities,
            "screen_entity": screen_entity, "chat_entities": chat_entities,
            "nudge_text": user_msg, "targets": targets, "coref_ask": res.ask if res.unresolved else "",
            "used_active": used_active, "resolution_ids": [] if widget_cmd else list(res.ids),
            # 017/018: lệnh widget không để lại ý định ghi cho lượt sau
            "pending_intent": "" if widget_cmd else res.new_pending_intent,
            "carried_intent": res.carried_intent,
            "page": page, **dump_tb(tb)}


def route(state: State, runtime: Runtime[Ctx]) -> dict:
    tb = runtime.context.tb
    text = state.get("text") or ""
    linked = state.get("linked") or []
    user_msg = state.get("nudge_text") or ""
    pre, read_only = None, False
    if not state.get("coref_ask") and any(u["age"] == 1 for u in tb.uploads):  # file mới → intent router deterministic
        user_msg += (f"\n[Người dùng đã đính kèm {len(tb.uploads)} file: "
                     + ", ".join(u["name"] for u in tb.uploads) + "]")
        if CERT_WRITE.search(text):
            pre = [("propose_calibration_from_certificate", {"machine_id": linked[0]} if linked else {})]
        else:
            pre = [("read_uploaded_certificate", {})]
            read_only = True                          # câu hỏi đọc → lượt này không đưa tool ghi cho LLM
        log("router.upload", tool=pre[0][0])
    c = runtime.context
    msg_ctx = (list(c.ctx_prefix)
               + (list(c.ctx) if c.ctx is not None else list(state.get("history") or [])[-12:]))
    user_prompt = (c.ctx_note + "\n\n" + user_msg) if c.ctx_note else user_msg
    msgs = [_system(tb)] + msg_ctx + [{"role": "user", "content": user_prompt}]
    calls, pending = [], []
    for i, (name, args) in enumerate(pre or []):      # tool do router chọn — chạy trước, LLM chỉ diễn giải
        out = call_tool(tb, name, args)
        tc = {"id": f"router{i}", "type": "function",
              "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
        msgs += [{"role": "assistant", "content": "", "tool_calls": [tc]},
                 {"role": "tool", "tool_call_id": tc["id"],
                  "content": tool_message(out)}]
        calls.append(_call_record(name, args, out))
        if name in WRITE_TOOLS and isinstance(out, dict) and out.get("action_id"):
            pending.append(out["action_id"])
    docs_msgs, rec, grounded = [], None, False
    page = state.get("page")
    if pre is None and not state.get("coref_ask"):
        docs_msgs, rec, grounded = doc_grounding(tb, (state.get("input") or {}).get("text") or "", linked,
                                                 state.get("targets") or [], page=page)
    if rec is not None:
        streaming.emit({"type": "tool_start", "tool": "search_docs",
                        "label": streaming.step_label("search_docs", rec["args"])})
        msgs += docs_msgs
        calls.append(rec)
        streaming.emit({"type": "tool_end", "tool": "search_docs", "error": None})
    t_mode = "read_only" if read_only else "all"
    raw_user_text = _raw_user_text(state)
    raw_query = strip_screen_prefix(state.get("text")
                                    or (state.get("input") or {}).get("text") or user_msg)
    selected = select_tools(raw_query, tb, tools_mode=t_mode,
                            linked=linked,
                            targets=state.get("targets") or state.get("resolution_ids") or [],
                            pending_ids=pending, page=page,
                            carried_intent=state.get("carried_intent") or "",
                            user_text=raw_user_text)
    return {"msgs": msgs, "nudge_text": user_msg, "calls": calls, "pending_ids": pending,
            "tools_mode": t_mode, "selected_tools": selected,
            "doc_grounded": grounded, "has_docs": rec is not None, **dump_tb(tb)}


def plan(state: State, runtime: Runtime[Ctx]) -> dict:
    if state.get("coref_ask"):
        return {"workflow": []}
    if any(c.get("origin") != "docs" for c in state.get("calls") or []) or state.get("tools_mode") == "read_only":
        return {"workflow": []}
    tb = runtime.context.tb
    raw = (state.get("input") or {}).get("text") or ""
    try:
        linked = tb.link_entities(raw)
    except Exception:  # noqa: BLE001
        linked = []
    wf = plan_workflow(raw, linked) or []
    if wf:
        try:
            getattr(tb.c, "_ensure", lambda: None)()
            tb.users()
            tb.machine_ids()
            lookup.departments(tb)
        except Exception as e:  # noqa: BLE001
            log("workflow.warm_error", error=str(e)[:200])
        streaming.emit({"type": "plan", "label": "Đang phân tích câu hỏi"})
        log("workflow.plan", steps=wf)
    return {"workflow": wf}


def decompose(state: State, runtime: Runtime[Ctx]) -> dict:
    """Chạy sau `plan`: câu ghép được tách thành phần đọc + phần ghi."""
    spec = getattr(getattr(runtime, "context", None), "planner", None) or SPEC

    def call(messages: list[dict]) -> dict:
        msg = runtime.context.llm.chat(messages, max_tokens=400)
        return json.loads(msg["content"])

    return make_decompose_node(spec, call)(state)


def outcomes(state: State, runtime: Runtime[Ctx]) -> dict:
    """Cập nhật trạng thái phần việc từ kết quả đọc và thẻ đang chờ."""
    parts = from_records(state.get("todo") or [])
    spec = getattr(getattr(runtime, "context", None), "planner", None) or SPEC
    reads = state.get("reads") or []
    for p in parts:
        if p.type == "read" and p.status == "pending" and any(r.get("tool") == p.tool for r in reads):
            p.status = "done"
    parts = apply_read_results(parts, reads, spec)
    parts = attribute_pending(parts, state.get("pending") or {})
    out = {"todo": to_records(parts) if not all_terminal(parts) else []}
    return out


def read_one(payload: dict, runtime: Runtime[Ctx]) -> dict:
    i, tool, args = payload["i"], payload["tool"], payload["args"]
    tb = runtime.context.tb
    if tool not in READ_WHITELIST:
        out = {"error": "BAD_ARGS", "message": "tool not allowed in workflow"}
    else:
        streaming.emit({"type": "tool_start", "tool": tool,
                        "label": streaming.step_label(tool, args)})
        try:
            out = call_tool(tb, tool, args)
        except (MsmAuthError, streaming.Cancelled):
            raise
        except Exception as e:  # noqa: BLE001
            out = {"error": "INTERNAL", "message": str(e)[:300]}
        streaming.emit({"type": "tool_end", "tool": tool,
                        "error": out.get("error") if isinstance(out, dict) else None})
    return {"reads": [{"i": i, "tool": tool, "args": args, "out": out}]}


GATHER_BUDGET = 16000


def gather(state: State, runtime: Runtime[Ctx]) -> dict:
    reads = sorted(state.get("reads") or [], key=lambda r: r["i"])

    def contents(values):
        return [tool_message(r["out"]) for r in values]

    texts = contents(reads)
    if sum(map(len, texts)) > GATHER_BUDGET:
        for read in reads:
            if read["tool"] == "get_machine_detail":
                out = read["out"]
                read["out"] = {k: out[k] for k in ("found", "machine", "currentStage", "currentCycle",
                                                      "nextDueDateAfterThisCycle", "historyCount") if k in out}
        texts = contents(reads)
    msgs, calls = list(state.get("msgs") or []), list(state.get("calls") or [])
    msgs.extend(exchange(
        [CallSpec(r["tool"], r["args"]) for r in reads],
        [f"plan{r['i']}" for r in reads],
        texts,
        batched=False,
        with_name=False,
    ))
    errors = []
    for read in reads:
        name, args, out = read["tool"], read["args"], read["out"]
        calls.append({**_call_record(name, args, out), "origin": "plan"})
        if isinstance(out, dict) and out.get("error"):
            errors.append(name)
    if errors:
        msgs.append({"role": "user", "content": "[Hệ thống] Nguồn lỗi: " + ", ".join(errors) +
                     " — nói rõ trong câu trả lời nguồn nào không lấy được."})
    wf_tools = {r["tool"] for r in reads}
    current_sel = set(state.get("selected_tools") or [])
    merged_tools = [n for n in ORDER if n in (current_sel | wf_tools)]
    ui_action = next((c.get("ui_action") for c in calls if c.get("ui_action")), None) or _highlight_action(state, calls)
    return {"msgs": msgs, "calls": calls, "reads": None, "plan_ran": True,
            "plan_calls": len(reads), "selected_tools": merged_tools, "ui_action": ui_action, **dump_tb(runtime.context.tb)}


def _tools(state: State) -> list[dict]:
    if state.get("retried") or state.get("tools_mode") == "all_static":
        return SCHEMAS
    selected = state.get("selected_tools")
    if not selected:
        if state.get("tools_mode") == "read_only":
            return [t for t in SCHEMAS if t["function"]["name"] not in WRITE_TOOLS]
        return SCHEMAS
    return [s for s in SCHEMAS if s["function"]["name"] in selected]


def _highlight_action(state: State, calls: list[dict]) -> dict | None:
    """019 Wave C: highlight mã máy người dùng nhắc tới, không lấy mã máy đang mở trên màn hình."""
    if ui.ui_intent(_raw_user_text(state)):
        return None
    ok_detail = [c for c in calls if c.get("tool") == "get_machine_detail"
                 and not c.get("error") and not c.get("clarify")]
    if not ok_detail and not any(c.get("tool") == "search_machines" and not c.get("error")
                                 and not c.get("clarify") for c in calls):
        return None
    raw_linked = state.get("raw_linked") if "raw_linked" in state else state.get("linked")
    detail_ids = [mid for c in ok_detail for mid in [(c.get("args") or {}).get("machine_id")] if mid]
    ids = cx.dedupe(list(raw_linked or []) + detail_ids)[:5]
    return {"type": "highlight", "machine_ids": ids} if ids else None


def _ui_fallback_tcs(text: str) -> list[dict]:
    """017 D3: hành động widget quyết định từ câu người dùng, cùng kiểu fallback navigate."""
    lang = ui.language_intent(text)
    if lang:
        log("guard.fallback_switch_language", lang=lang)
        return [{"id": "call_switch_language_fallback", "type": "function",
                 "function": {"name": "switch_language", "arguments": json.dumps({"lang": lang})}}]
    op = ui.history_intent(text)
    if op:
        log("guard.fallback_browser_history", op=op)
        return [{"id": "call_browser_history_fallback", "type": "function",
                 "function": {"name": "browser_history", "arguments": json.dumps({"op": op})}}]
    table = ui.table_intent(text)
    if table:
        args = {k: v for k, v in table.items() if k != "type"}
        log("guard.fallback_table_action", op=table["op"])
        return [{"id": "call_table_action_fallback", "type": "function",
                 "function": {"name": "table_action", "arguments": json.dumps(args, ensure_ascii=False)}}]
    menu = ui.menu_intent(text)
    if menu:
        log("guard.fallback_menu_action", op=menu)
        return [{"id": "call_menu_action_fallback", "type": "function",
                 "function": {"name": "menu_action", "arguments": json.dumps({"op": menu})}}]
    point = ui.point_intent(text)
    if point:
        log("guard.fallback_point_element", target=point)
        return [{"id": "call_point_element_fallback", "type": "function",
                 "function": {"name": "point_element", "arguments": json.dumps({"target": point})}}]
    noti = ui.notifications_intent(text)
    if noti:
        log("guard.fallback_notifications_panel", op=noti)
        return [{"id": "call_notifications_panel_fallback", "type": "function",
                 "function": {"name": "notifications_panel", "arguments": json.dumps({"op": noti})}}]
    msearch = ui.menu_search_intent(text)
    if msearch:
        log("guard.fallback_menu_search", text=msearch)
        return [{"id": "call_menu_search_fallback", "type": "function",
                 "function": {"name": "menu_search", "arguments": json.dumps({"text": msearch}, ensure_ascii=False)}}]
    logout = ui.logout_intent(text)
    if logout:
        log("guard.fallback_logout_site")
        return [{"id": "call_logout_site_fallback", "type": "function",
                 "function": {"name": "logout_site", "arguments": "{}"}}]
    mread = ui.mark_read_intent(text)
    if mread:
        log("guard.fallback_mark_notifications_read")
        return [{"id": "call_mark_notifications_read_fallback", "type": "function",
                 "function": {"name": "mark_notifications_read", "arguments": "{}"}}]
    return []


def llm(state: State, runtime: Runtime[Ctx]) -> dict:
    step = state.get("step") or 0
    if step >= config.AGENT_MAX_STEPS:
        return {"answer": "Xin lỗi, tôi chưa hoàn tất được yêu cầu trong giới hạn số bước."}
    if step == 0 and state.get("coref_ask"):
        # Câu đổi ngôn ngữ/lịch sử không phụ thuộc máy đang chọn: chạy trước câu hỏi làm rõ máy.
        ui_tcs = _ui_fallback_tcs(_raw_user_text(state))
        if ui_tcs:
            return {"msgs": list(state.get("msgs") or []) + [
                {"role": "assistant", "content": "", "tool_calls": ui_tcs}]}
        return {"answer": state["coref_ask"]}
    msgs = list(state.get("msgs") or [])
    pending_note = render_pending(from_records(state.get("todo") or []))
    if pending_note:
        # Gateway requires a system message only at position 0. Fold the note
        # into the last user turn instead of appending a mid-conversation system.
        for i in range(len(msgs) - 1, -1, -1):
            if msgs[i].get("role") == "user":
                msgs[i] = {**msgs[i], "content": f"{msgs[i].get('content', '')}\n\n{pending_note}"}
                break
        else:
            msgs = msgs + [{"role": "user", "content": pending_note}]
    tools = _tools(state)
    streaming.emit({"type": "llm_wait", "step": step})
    msg = runtime.context.llm.chat(msgs, tools)
    tcs = msg.get("tool_calls") or []
    nudge_txt = state.get("nudge_text") or ""
    orig_text = state.get("text") or nudge_txt
    if not tcs and step == 0 and not state.get("plan_ran") and should_nudge(
            strip_screen_prefix(nudge_txt), msg.get("content") or "", state.get("linked") or [],
            doc_grounded=bool(state.get("doc_grounded")), targets=state.get("targets") or []):
        log("guard.force_tool", reason="no tool call on data/action request")
        # (không dùng tool_choice=required: Qwen3.5-9B sinh vô tận ~14k token — đo 04/11)
        msg = runtime.context.llm.chat(
            msgs + [{"role": "user", "content": nudge_message(
                orig_text, has_docs=bool(state.get("has_docs")), targets=state.get("targets") or [])}],
            tools)
        tcs = msg.get("tool_calls") or []
    if not tcs:
        linked = state.get("linked") or []
        fallback_args = None
        form_calls = [c["form"] for c in (state.get("calls") or []) if c.get("form")]
        has_write = any(c.get("tool") in WRITE_TOOLS for c in (state.get("calls") or [])) or bool(state.get("pending_ids"))
        if not form_calls and not has_write:
            ui_tcs = _ui_fallback_tcs(_raw_user_text(state)) if step == 0 else []
            if ui_tcs:
                return {"msgs": msgs + [{"role": "assistant", "content": "", "tool_calls": ui_tcs}]}
            stripped_orig = strip_screen_prefix(orig_text)
            if step == 0 and not state.get("plan_ran"):
                # H31 18/11: câu hỏi thông tin đúng một máy đã nhận diện mà model vẫn không gọi tool sau nudge.
                info_tcs = info_request_tcs(orig_text, linked)
                if info_tcs:
                    log("guard.fallback_info_request", machine_id=linked[0])
                    return {"msgs": msgs + [{"role": "assistant", "content": "", "tool_calls": info_tcs}]}
                # D1 18/11: câu xin bản tin mà model vẫn không gọi tool sau khi bị bỏ ground.
                digest = digest_tcs(orig_text)
                if digest:
                    log("guard.fallback_digest")
                    return {"msgs": msgs + [{"role": "assistant", "content": "", "tool_calls": digest}]}
            if step == 0 and NAV_INTENT_RE.search(stripped_orig.strip()):
                try:  # chỉ mã máy do người dùng gõ; mã máy đang mở (tiền tố màn hình) không tính
                    own_linked = tb.link_entities(stripped_orig)
                except Exception:  # noqa: BLE001
                    own_linked = []
                nav_match = resolve_nav_target(stripped_orig, own_linked)
                if nav_match:
                    target, mid = nav_match
                    log("guard.fallback_navigate_page", target=target, machine_id=mid)
                    nav_args = {"target": target}
                    if mid:
                        nav_args["machine_id"] = mid
                    tcs = [{"id": "call_navigate_page_fallback", "type": "function",
                            "function": {"name": "navigate_page", "arguments": json.dumps(nav_args)}}]
                    return {"msgs": msgs + [{"role": "assistant", "content": "", "tool_calls": tcs}]}
            elif step == 0 and should_fallback_create_form(stripped_orig):
                log("guard.fallback_prepare_form", reason="create intent without tool call")
                fallback_args = {"kind": "create_machine"}
            elif should_fallback_calib_form(stripped_orig, linked):
                log("guard.fallback_prepare_form", reason="calibration intent without form/write tool")
                fallback_args = {"kind": "record_calibration", "machine_id": linked[0]}
            elif should_fallback_judge_form(stripped_orig, linked):
                log("guard.fallback_prepare_form", reason="judge intent without form/write tool")
                fallback_args = {"kind": "judge", "machine_id": linked[0]}
            elif should_fallback_update_form(stripped_orig, linked):
                log("guard.fallback_prepare_form", reason="update intent without form/write tool")
                fallback_args = {"kind": "update_machine", "machine_id": linked[0]}
        if fallback_args is not None:
            tcs = [{"id": "call_prepare_form_fallback", "type": "function",
                    "function": {"name": "prepare_form", "arguments": json.dumps(fallback_args)}}]
            return {"msgs": msgs + [{"role": "assistant", "content": "", "tool_calls": tcs}]}
        ans = (msg.get("content") or "").strip()
        nav_info = state.get("nav") or next((c.get("nav") for c in (state.get("calls") or []) if c.get("nav")), None)
        if step > 0 and not ans and nav_info:
            ans = f"Đang chuyển đến màn hình {nav_info.get('title', 'yêu cầu')}…"
        elif step > 0 and not ans and form_calls:
            title = form_calls[0].get("schema", {}).get("title") or "biểu mẫu"
            ans = f"Đã mở form {title}. Bạn vui lòng điền các thông tin vào form bên dưới."
        return {"answer": ans}
    return {"msgs": msgs + [{"role": "assistant", "content": msg.get("content") or "", "tool_calls": tcs}]}


MAX_CALLS_PER_ROUND = 6


def tools(state: State, runtime: Runtime[Ctx]) -> dict:
    tb = runtime.context.tb
    msgs = list(state.get("msgs") or [])
    calls = list(state.get("calls") or [])
    pending = list(state.get("pending_ids") or [])
    tcs = list(msgs[-1].get("tool_calls") or [])
    seen = {
        CallSpec(str(c.get("tool") or ""), dict(c.get("args") or {})).key()
        for c in calls if c.get("origin") != "docs"
    }
    run_calls, refused = cap_round(tcs, seen=set(seen), limit=MAX_CALLS_PER_ROUND)
    refused_ids = {id(tc) for tc in refused}
    for tc in tcs:
        name = tc["function"]["name"]
        try:
            args = json.loads(tc["function"].get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {}
        streaming.emit({"type": "tool_start", "tool": name, "label": streaming.step_label(name, args)})
        key = CallSpec(name, args if isinstance(args, dict) else {}).key()
        if id(tc) in refused_ids:
            if key in seen:
                out = {"error": "DUPLICATE", "message": "Đã gọi tool này với cùng tham số trong lượt này — dùng kết quả trước đó và trả lời người dùng ngay."}
            else:
                out = {"error": "ROUND_CAP", "message": "Quá giới hạn số lần gọi tool trong một lượt — dùng kết quả đã có để trả lời người dùng ngay."}
        else:
            seen.add(key)
            out = call_tool(tb, name, args)
        rec = _call_record(name, args, out)
        calls.append(rec)
        streaming.emit({"type": "tool_end", "tool": name, "error": rec["error"]})
        if name in WRITE_TOOLS and isinstance(out, dict) and out.get("action_id"):
            pending.append(out["action_id"])
        msgs.append({"role": "tool", "tool_call_id": tc.get("id", name),
                     "content": tool_message(out)})
    if not ui.filter_ui_action(calls, _raw_user_text(state)):
        for rec in calls:
            rec.pop("ui_action", None)
    ui_action = next((c.get("ui_action") for c in calls if c.get("ui_action")), None)
    if not ui_action:
        ui_action = _highlight_action(state, calls)
    nav = next((c.get("nav") for c in calls if c.get("nav")), None)
    return {"msgs": msgs, "calls": calls, "pending_ids": pending,
            "ui_action": ui_action, "nav": None if ui_action else nav,
            "step": (state.get("step") or 0) + 1, **dump_tb(tb)}


def guard(state: State, runtime: Runtime[Ctx]) -> dict:
    out = {"answer": state.get("answer") or "", "tool_calls": state.get("calls") or [],
           "pending_ids": state.get("pending_ids") or [], "ui_action": state.get("ui_action")}
    text = state.get("text") or ""
    fallback = False
    if not state.get("coref_ask") and fake_action(text, out, doc_grounded=bool(state.get("doc_grounded")),
                                                  linked=state.get("linked") or []):
        if not state.get("retried"):
            # Guard chống "bịa thao tác": LLM nói đã soạn/đã làm nhưng không có PendingAction thật.
            # Nguyên nhân đo được: model 9B bắt chước câu trả lời trước trong history → chạy lại với context sạch.
            log("guard.fake_action", answer=out["answer"][:200])
            linked = state.get("linked") or []
            mem = (f"{memory_line(state.get('entities') or [])}\n\n"
                   if (state.get("allow_context") or has_coreference_marker(text)) else "")
            clean = [_system(runtime.context.tb),
                     {"role": "user", "content": f"{mem}Yêu cầu: {text}"}]
            clean[-1]["content"] += (f"\n[Mã máy nhận diện: {', '.join(linked)}]" if linked else "")
            clean.extend([m for m in state.get("msgs") or []
                          if str(m.get("tool_call_id", "")).startswith(("plan", "docs")) or
                          any(str(tc.get("id", "")).startswith(("plan", "docs"))
                              for tc in m.get("tool_calls") or [])])
            return {"msgs": clean, "nudge_text": text, "retried": True,
                    "calls": [c for c in state.get("calls") or [] if c.get("origin") in ("plan", "docs")],
                    "pending_ids": [], "step": 0, "tools_mode": "all", "selected_tools": None, "answer": ""}
        out = {**out, "answer": FAKE_FALLBACK if state.get("linked") else FAKE_FALLBACK_GENERIC}
        fallback = True
    out = fix_claim(out)
    out = fix_ui_claim(out, _raw_user_text(state))
    for note in ui.action_notes(state.get("ui_action"), _raw_user_text(state)):
        if note not in out["answer"]:
            out["answer"] = (out["answer"].rstrip() + "\n\n" + note).strip()
    out["answer"] = cx.compose_partial(out["answer"], state.get("targets") or [], out["tool_calls"])
    ret = {"answer": out["answer"], "msgs": []}
    if state.get("pending_ids"):
        ret["pending_intent"] = ""
    if fallback:
        ret["fallback"] = True
    return ret


def decision(state: State, runtime: Runtime[Ctx]) -> dict:
    tb = runtime.context.tb
    inp = state.get("input") or {}
    action_id = inp.get("action_id")
    out = {**_reset_turn(), "result": None, **dump_tb(tb)}
    if action_id not in tb.pending:
        return out
    if inp.get("type") == "cancel":
        tb.pending.pop(action_id, None)
        log("action.cancelled", id=action_id, by=tb.c.username)
        return {**out, "result": {"ok": True}, **dump_tb(tb)}
    pa = tb.pending[action_id]
    try:
        expired = rules.now() > dt.datetime.fromisoformat(pa.preview()["expires_at"])
    except (TypeError, ValueError):
        expired = False
    if expired:
        tb.pending.pop(action_id, None)
        log("action.expired", id=action_id, by=tb.c.username)
        toolbox.audit(tb.c.username, pa, {"ok": False, "steps": []})
        return {**out, "result": {"ok": False, "error": "EXPIRED"}, **dump_tb(tb)}
    # Thẻ rời pending sang kênh bền inflight TRƯỚC khi ghi: checkpoint (durability="sync")
    # giữ được việc "đã gỡ thẻ" kể cả khi tiến trình chết trong lúc ghi.
    tb.inflight[action_id] = tb.pending.pop(action_id)
    log("action.inflight", id=action_id, by=tb.c.username)
    return {**out, "result": {}, **dump_tb(tb)}


def _fallback_answer(res: dict) -> str:
    """Câu trả lời dựng bằng code khi LLM diễn đạt kết quả lỗi/bận — thao tác đã ghi rồi thì phải báo được."""
    if res.get("ok"):
        verification = json.dumps(res.get("verification") or {}, ensure_ascii=False, default=str)
        return "Đã thực hiện thành công. Kiểm chứng: " + verification[:800]
    if res.get("error") == "API":
        return ("Chưa thực hiện được vì hệ thống MSM lỗi tạm thời; thẻ vẫn còn để bấm lại. "
                + str(res.get("message") or "")[:300])
    if res.get("error") == "STALE":
        return ("Chưa ghi gì: dữ liệu không còn hợp lệ. " + str(res.get("message") or "")[:300])
    where = f" ở bước {res.get('failed_step')}" if res.get("failed_step") else ""
    return f"Thao tác thất bại{where}."


def execute(state: State, runtime: Runtime[Ctx]) -> dict:
    tb = runtime.context.tb
    action_id = (state.get("input") or {}).get("action_id")
    # Thẻ đã được decision chuyển sang inflight (state bền). Đặt tạm lại vào pending để
    # Toolbox.confirm dùng nguyên logic cũ; cuối nút mới xoá inflight.
    pa = tb.inflight.get(action_id)
    if pa is not None:
        tb.pending[action_id] = pa
    res = tb.confirm(action_id)
    tb.inflight.pop(action_id, None)
    history = list(state.get("history") or [])
    if res.get("error") == "CHANGED":
        new_id = res["pending"]["action_id"]
        answer = ("Dữ liệu đã thay đổi kể từ lúc soạn nên chưa ghi gì. Thẻ mới: "
                  + res["pending"]["summary"] + " — bấm Xác nhận trên thẻ mới để thực hiện.")
        history += [{"role": "user", "content": "xác nhận"},
                    {"role": "assistant",
                     "content": f"[Thao tác {action_id} chưa thực thi: dữ liệu đã đổi, thẻ mới {new_id}]"}]
        return {"answer": answer, "result": res, "pending_ids": [new_id], "history": history, **dump_tb(tb)}
    note = ("[HỆ THỐNG] Người dùng đã xác nhận thao tác " + action_id + ". Kết quả thực thi + kiểm chứng: "
            + json.dumps(llm_result(res), ensure_ascii=False, default=str)[:4000]
            + "\nHãy báo kết quả ngắn gọn cho người dùng (thành công/thất bại, trạng thái mới).")
    c = runtime.context
    msg_ctx = (list(c.ctx_prefix)
               + (list(c.ctx) if c.ctx is not None else history[-12:]))
    user_msg = (c.ctx_note + "\n\n" + note) if c.ctx_note else note
    try:
        msg = runtime.context.llm.chat([_system(tb)] + msg_ctx + [{"role": "user", "content": user_msg}])
        answer = (msg.get("content") or "").strip()
    except Exception as e:                                  # noqa: BLE001 — đã ghi rồi, không được ném sau đó
        log("execute.phrase_failed", id=action_id, error=str(e)[:200])
        answer = _fallback_answer(res)
    status = "THÀNH CÔNG" if res.get("ok") else (
        "CHƯA THỰC HIỆN" if res.get("error") in ("STALE", "API") else "THẤT BẠI")
    history += [{"role": "user", "content": "xác nhận"},
                {"role": "assistant", "content": f"[Đã thực thi thao tác {action_id}: {status}]"}]
    return {"answer": answer, "result": res, "pending_ids": [], "history": history, **dump_tb(tb)}


def continue_pending(state: State, runtime: Runtime[Ctx]) -> dict:
    """Mở phần ghi tiếp theo sau xác nhận/huỷ, không cần tin nhắn người dùng mới."""
    parts = from_records(state.get("todo") or [])
    if not any(p.status == "pending" and p.type == "write" for p in parts):
        return {}
    tb = runtime.context.tb
    tools = [s for s in SCHEMAS if s["function"]["name"] in WRITE_TOOLS]
    c = runtime.context
    history = list(state.get("history") or [])
    msg_ctx = list(c.ctx_prefix) + (list(c.ctx) if c.ctx is not None else history[-12:])
    msgs = [_system(tb)] + msg_ctx + [
        {"role": "user", "content": f"Yêu cầu còn lại:\n{render_pending(parts)}"}]
    try:
        msg = runtime.context.llm.chat(msgs, tools)
    except Exception as e:                                  # noqa: BLE001 — không làm hỏng lượt đã xử lý
        log("continue_pending.failed", error=str(e)[:200])
        return {}
    tcs = [tc for tc in (msg.get("tool_calls") or [])
           if str((tc.get("function") or {}).get("name") or "").startswith("propose_")]
    if tcs:
        return {"msgs": msgs + [{"role": "assistant", "content": msg.get("content") or "",
                                 "tool_calls": tcs}]}
    return {"answer": (msg.get("content") or "").strip()}


def _format_step(c: dict) -> str:
    tool = c.get("tool") or ""
    args = c.get("args") or {}
    if tool == "get_machine_detail":
        mid = args.get("machine_id") or ""
        return f"Xem chi tiết thiết bị {mid}".strip() if mid else "Xem chi tiết thiết bị"
    if tool == "search_machines":
        kw = args.get("keyword") or args.get("department") or ""
        return f"Tìm kiếm thiết bị {kw}".strip() if kw else "Tìm kiếm danh mục thiết bị"
    if tool == "get_calibration_plan":
        return "Kiểm tra kế hoạch hiệu chuẩn thiết bị"
    if tool == "get_msa_plan":
        return "Kiểm tra kế hoạch MSA thiết bị"
    if tool == "get_overview":
        return "Tổng hợp số liệu tình trạng thiết bị hôm nay"
    if tool == "search_docs":
        q = args.get("query") or ""
        return f"Tra cứu tài liệu quy trình: {q}" if q else "Tra cứu tài liệu quy trình"
    if tool == "navigate_page":
        p = args.get("page") or ""
        return f"Chuyển hướng trang {p}".strip()
    return streaming.step_label(tool, args)


def _build_pills(state: State, calls: list[dict], entities: list[str]) -> list[str]:
    tools_called = {c.get("tool") for c in calls}
    if "get_executive_report" in tools_called or "get_urgent_actions" in tools_called:
        report_call = next((c for c in calls if c.get("tool") in ("get_executive_report", "get_urgent_actions") and not c.get("error")), None)
        if report_call and report_call.get("pill_targets"):
            return [t["action"] for t in report_call["pill_targets"]][:3]

    mid = None
    for c in calls:
        if c.get("clarify") or c.get("error"):
            continue
        args = c.get("args") or {}
        if args.get("machine_id"):
            mid = args["machine_id"]
            break

    if not mid:
        if "get_overview" in tools_called:
            return [
                "Thiết bị quá hạn hiệu chuẩn",
                "Thiết bị sắp đến hạn trong 7 ngày",
                "Danh sách toàn bộ thiết bị",
            ]
        if "search_docs" in tools_called:
            return [
                "Quy trình hiệu chuẩn nội bộ",
                "Cách phán định kết quả",
            ]

    if not mid and entities and (state.get("raw_linked") or state.get("targets") or (state.get("linked") if "raw_linked" not in state else None)):
        mid = entities[0]

    pills: list[str] = []
    if mid:
        if "get_machine_detail" in tools_called or "search_machines" in tools_called:
            pills = [
                f"Lịch sử hiệu chuẩn {mid}",
                f"Kế hoạch hiệu chuẩn {mid}",
                f"Đổi trạng thái {mid}",
            ]
        elif "get_calibration_plan" in tools_called:
            pills = [
                f"Nhập hiệu chuẩn cho {mid}",
                f"Xem chi tiết máy {mid}",
            ]
        else:
            pills = [
                f"Thông tin chi tiết {mid}",
                f"Lịch sử hiệu chuẩn {mid}",
            ]
    return pills[:3]


def answer(state: State, runtime: Runtime[Ctx]) -> dict:
    calls = state.get("calls") or []
    raw_linked = state.get("raw_linked") or []
    targets = state.get("targets") or []
    text = state.get("text") or ""
    entities, active, age = cx.after_turn(
        list(state.get("entities") or []), list(state.get("active_set") or []),
        int(state.get("active_age") or 0), calls, bool(state.get("used_active")))
    entities, entity_age = cx.advance_entities(
        entities, int(state.get("entity_age") or 0), calls, raw_linked, targets)
    screen_ent = state.get("screen_entity")
    chat_entities = list(state.get("chat_entities") or [])
    chat_mids = [
        mid for c in calls
        if not c.get("error") and not c.get("clarify")
        for mid in [(c.get("args") or {}).get("machine_id")]
        if mid and (mid != screen_ent or mid in raw_linked or mid in targets
                    or has_coreference_marker(text))
    ]
    if chat_mids:
        chat_entities = cx.merge_entities(chat_entities, chat_mids)
    chat_entities = [e for e in chat_entities if e in entities]
    history = list(state.get("history") or []) + [
        {"role": "user", "content": state.get("text") or ""},
        {"role": "assistant",
         "content": FALLBACK_HISTORY if state.get("fallback") else compact(state.get("answer") or "")}]
    message_id = uuid.uuid4().hex
    answers = dict(state.get("answers") or {})            # kênh bền cho góp ý; history không đổi định dạng
    answers[message_id] = {"question": state.get("text") or "", "answer": state.get("answer") or "",
                           "tool_calls": calls,
                           "views": [c["view"] for c in calls if c.get("view")],
                           "forms": [c["form"] for c in calls if c.get("form")],
                           "ts": rules.now().isoformat(timespec="seconds")}
    answers = dict(list(answers.items())[-50:])
    streaming.emit({"type": "answer", "text": state.get("answer") or ""})   # chỉ ở đây: câu đã qua guard
    steps = [_format_step(c) for c in calls if c.get("tool")]
    pills = _build_pills(state, calls, entities)
    return {"history": history, "entities": entities, "entity_age": entity_age,
            "chat_entities": chat_entities, "active_set": active, "active_age": age,
            "msgs": [], "message_id": message_id, "answers": answers,
            "steps": steps, "pills": pills}
