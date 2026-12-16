"""Vòng lặp Agent (ReAct tool-calling) trên LLM nội bộ OpenAI-compatible (llama-server Qwen3.5-9B)."""
from __future__ import annotations

import json

from . import config, context as cx, rules, streaming
from .guards import (ACTION_WORDS, CERT_WRITE, FAKE_FALLBACK, FAKE_FALLBACK_GENERIC, FALLBACK_HISTORY,
                           NUDGE, asks_for_info, call_tool, compact, context_user_msg, extract_screen_machine,
                           fake_action, fix_claim, has_coreference_marker,
                           llm_result, memory_line, needs_tool, should_nudge, nudge_message, should_fallback_create_form,
                           should_fallback_update_form, should_fallback_calib_form, should_fallback_judge_form,
                           sanitize_screen_param, start_turn, strip_screen_prefix, info_request_tcs, digest_tcs)
from .graph.docs import doc_grounding
from .llm import LLM
from .prompts import SYSTEM
from .tools import SCHEMAS, WRITE_TOOLS, Toolbox
from .tools.selection import select_tools
from .trace import log
from .tools.views import extract_view, tool_message
from .forms import extract_form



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
    view, form = extract_view(out), extract_form(name, out)
    if view is not None:
        rec["view"] = view
    if form is not None:
        rec["form"] = form
    ents = cx.entities_from_output(name, out)
    if ents:
        rec["entities"] = ents
    return rec

class Agent:
    def __init__(self, toolbox: Toolbox, llm: LLM | None = None):
        self.tb = toolbox
        self.llm = llm or LLM()
        self.tb.llm = self.llm
        self.history: list[dict] = []
        self.entities: list[str] = []           # memory thực thể: mã máy vừa nhắc (giải "máy đó")
        self.entity_age = 0
        self.screen_entity: str | None = None
        self.chat_entities: list[str] = []
        self.active_set: list[str] = []         # máy của kết quả list gần nhất (006 Q-C)
        self.active_age = 0
        self.pending_intent = ""
        self.carried_intent = ""
        self.last_targets: list[str] = []

    def _system(self):
        return {"role": "system", "content": SYSTEM.format(today=rules.now().strftime("%d/%m/%Y"),
                                                           user=self.tb.c.username)}

    def ask(self, text: str, screen_id: str | None = None) -> dict:
        """Trả {answer, tool_calls, pending_ids}."""
        screen_id = sanitize_screen_param(screen_id) or sanitize_screen_param(extract_screen_machine(text))
        prev_screen = self.screen_entity
        if prev_screen and prev_screen != screen_id and prev_screen not in self.chat_entities:
            self.entities = [e for e in self.entities if e != prev_screen]
        if screen_id:
            self.entities = cx.merge_entities(self.entities, [screen_id])
            self.screen_entity = screen_id
        else:
            self.screen_entity = None
        raw = strip_screen_prefix(text)
        try:
            linked = self.tb.link_entities(text)
        except Exception:  # noqa: BLE001 — không để entity linking làm hỏng lượt hỏi
            linked = []
        try:
            raw_linked = self.tb.link_entities(raw)
        except Exception:  # noqa: BLE001
            raw_linked = []
        if linked:
            self.entities = cx.merge_entities(self.entities, linked)
            log("entity.link", ids=linked)
        if raw_linked:
            self.chat_entities = cx.merge_entities(self.chat_entities, raw_linked)
        res = cx.resolve_turn(raw, linked, self.entities, self.active_set, screen_id, self.pending_intent)
        targets = cx.turn_targets(res, raw)
        allow_context = bool(targets or res.derived or res.carried_intent)
        self.last_targets = targets
        self.pending_intent = res.new_pending_intent
        self.carried_intent = res.carried_intent
        start_turn(self.tb, text, targets)
        user_msg = context_user_msg(text, linked, self.entities, allow_context=allow_context)
        hint = cx.context_hint(res)
        if hint:
            user_msg += "\n" + hint
        self.tb.tick_uploads()
        used_active = res.marker in ("count", "all", "ordinal", "fallback") and (res.derived or res.unresolved)
        if res.unresolved:
            out = {"answer": res.ask, "tool_calls": [], "pending_ids": []}
            self.history += [{"role": "user", "content": text},
                             {"role": "assistant", "content": compact(out["answer"])}]
            self.entities, self.active_set, self.active_age = cx.after_turn(
                self.entities, self.active_set, self.active_age, out["tool_calls"], used_active)
            self.entities, self.entity_age = cx.advance_entities(
                self.entities, self.entity_age, out["tool_calls"], raw_linked, targets)
            self.chat_entities = [e for e in self.chat_entities if e in self.entities]
            return out
        pre, read_only = None, False
        if any(u["age"] == 1 for u in self.tb.uploads):    # file vừa tải lên → intent router deterministic
            user_msg += (f"\n[Người dùng đã đính kèm {len(self.tb.uploads)} file: "
                         + ", ".join(u["name"] for u in self.tb.uploads) + "]")
            if CERT_WRITE.search(text):
                pre = [("propose_calibration_from_certificate", {"machine_id": linked[0]} if linked else {})]
            else:
                pre = [("read_uploaded_certificate", {})]
                read_only = True                  # câu hỏi đọc → lượt này không đưa tool ghi cho LLM
            log("router.upload", tool=pre[0][0])
        extra_msgs, extra_calls, rec, grounded = [], [], None, False
        if pre is None:
            extra_msgs, rec, grounded = doc_grounding(self.tb, strip_screen_prefix(text), linked, targets)
            if rec is not None:
                streaming.emit({"type": "tool_start", "tool": "search_docs",
                                "label": streaming.step_label("search_docs", rec["args"])})
                streaming.emit({"type": "tool_end", "tool": "search_docs", "error": None})
                extra_calls = [rec]
        msgs = [self._system()] + self.history[-12:] + [{"role": "user", "content": user_msg}]
        t_mode = "read_only" if read_only else "all"
        selected = select_tools(text, self.tb, tools_mode=t_mode,
                                linked=linked, targets=targets or list(res.ids),
                                carried_intent=self.carried_intent,
                                user_text=raw)
        tools = [s for s in SCHEMAS if s["function"]["name"] in selected]
        out = self._run(msgs, user_msg, pre, tools, linked, extra_msgs=extra_msgs, extra_calls=extra_calls,
                        doc_grounded=grounded, has_docs=bool(extra_calls), targets=targets)
        fallback = False
        if fake_action(text, out, doc_grounded=grounded, linked=linked):
            # Guard chống "bịa thao tác": LLM nói đã soạn/đã làm nhưng không có PendingAction thật.
            # Nguyên nhân đo được: model 9B bắt chước câu trả lời trước trong history → chạy lại với context sạch.
            log("guard.fake_action", answer=out["answer"][:200])
            mem = (f"{memory_line(self.entities)}\n\n"
                   if (allow_context or has_coreference_marker(text)) else "")
            clean = [self._system(), {"role": "user", "content": f"{mem}Yêu cầu: {text}"}]
            clean[-1]["content"] += (f"\n[Mã máy nhận diện: {', '.join(linked)}]" if linked else "")
            out2 = self._run(clean, text, linked=linked, extra_msgs=extra_msgs, extra_calls=extra_calls,
                             doc_grounded=grounded, has_docs=bool(extra_calls), targets=targets)
            if fake_action(text, out2, doc_grounded=grounded, linked=linked):
                out = {**out2, "answer": FAKE_FALLBACK if linked else FAKE_FALLBACK_GENERIC}
                fallback = True
            else:
                out = out2
        out = fix_claim(out)
        out["answer"] = cx.compose_partial(out["answer"], targets, out["tool_calls"])
        if out.get("pending_ids"):
            self.pending_intent = ""
        self.history += [{"role": "user", "content": text},
                         {"role": "assistant",
                          "content": FALLBACK_HISTORY if fallback else compact(out["answer"])}]
        calls = out["tool_calls"]
        self.entities, self.active_set, self.active_age = cx.after_turn(
            self.entities, self.active_set, self.active_age, calls, used_active)
        self.entities, self.entity_age = cx.advance_entities(
            self.entities, self.entity_age, calls, raw_linked, targets)
        chat_mids = [
            mid for c in calls
            if not c.get("error") and not c.get("clarify")
            for mid in [(c.get("args") or {}).get("machine_id")]
            if mid and (mid != self.screen_entity or mid in raw_linked or mid in targets
                        or has_coreference_marker(text))
        ]
        if chat_mids:
            self.chat_entities = cx.merge_entities(self.chat_entities, chat_mids)
        self.chat_entities = [e for e in self.chat_entities if e in self.entities]
        return out

    def _memory(self) -> str:
        return memory_line(self.entities)

    def _run(self, msgs: list[dict], text: str, pre: list[tuple[str, dict]] | None = None,
             tools: list[dict] | None = None, linked: list[str] | None = None,
             extra_msgs: list[dict] | None = None, extra_calls: list[dict] | None = None,
             doc_grounded: bool = False, has_docs: bool = False,
             targets: list[str] | None = None) -> dict:
        tools = tools or SCHEMAS
        msgs = list(msgs)
        calls, pending = [], []
        for i, (name, args) in enumerate(pre or []):      # tool do router chọn — chạy trước, LLM chỉ diễn giải
            out = call_tool(self.tb, name, args)
            tc = {"id": f"router{i}", "type": "function",
                  "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
            msgs += [{"role": "assistant", "content": "", "tool_calls": [tc]},
                     {"role": "tool", "tool_call_id": tc["id"],
                      "content": tool_message(out)}]
            calls.append(_call_record(name, args, out))
            if name in WRITE_TOOLS and isinstance(out, dict) and out.get("action_id"):
                pending.append(out["action_id"])
        msgs += list(extra_msgs or [])
        calls += list(extra_calls or [])
        for step in range(config.AGENT_MAX_STEPS):
            msg = self.llm.chat(msgs, tools)
            tcs = msg.get("tool_calls") or []
            if not tcs and step == 0 and should_nudge(text, msg.get("content") or "", linked,
                                                      doc_grounded=doc_grounded, targets=targets or ()):
                log("guard.force_tool", reason="no tool call on data/action request")
                # (không dùng tool_choice=required: Qwen3.5-9B sinh vô tận ~14k token — đo 04/11)
                nudge = msgs + [{"role": "user", "content": nudge_message(
                    text, has_docs=has_docs, targets=targets or ())}]
                msg = self.llm.chat(nudge, tools)
                tcs = msg.get("tool_calls") or []
            if not tcs:
                fallback_args = None
                form_calls = [c["form"] for c in calls if c.get("form")]
                has_write = any(c.get("tool") in WRITE_TOOLS for c in calls) or bool(pending)
                if not form_calls and not has_write:
                    # H31 18/11: câu hỏi thông tin đúng một máy đã nhận diện mà model vẫn không gọi tool sau nudge.
                    info_tcs = info_request_tcs(text, linked or []) if step == 0 else []
                    digest_fallback = digest_tcs(text) if step == 0 else []
                    if info_tcs:
                        log("guard.fallback_info_request", machine_id=linked[0])
                        tcs = info_tcs
                    elif digest_fallback:
                        log("guard.fallback_digest")
                        tcs = digest_fallback
                    elif step == 0 and should_fallback_create_form(text):
                        log("guard.fallback_prepare_form", reason="create intent without tool call")
                        fallback_args = {"kind": "create_machine"}
                    elif should_fallback_calib_form(text, linked or []):
                        log("guard.fallback_prepare_form", reason="calibration intent without form/write tool")
                        fallback_args = {"kind": "record_calibration", "machine_id": linked[0]}
                    elif should_fallback_judge_form(text, linked or []):
                        log("guard.fallback_prepare_form", reason="judge intent without form/write tool")
                        fallback_args = {"kind": "judge", "machine_id": linked[0]}
                    elif should_fallback_update_form(text, linked or []):
                        log("guard.fallback_prepare_form", reason="update intent without form/write tool")
                        fallback_args = {"kind": "update_machine", "machine_id": linked[0]}
                if fallback_args is not None:
                    tcs = [{"id": "call_prepare_form_fallback", "type": "function",
                            "function": {"name": "prepare_form", "arguments": json.dumps(fallback_args)}}]
                elif not tcs:
                    ans = (msg.get("content") or "").strip()
                    if step > 0 and not ans and form_calls:
                        title = form_calls[0].get("schema", {}).get("title") or "biểu mẫu"
                        ans = f"Đã mở form {title}. Bạn vui lòng điền các thông tin vào form bên dưới."
                    return {"answer": ans, "tool_calls": calls, "pending_ids": pending}
            msgs.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": tcs})
            for tc in tcs:
                name = tc["function"]["name"]
                try:
                    args = json.loads(tc["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                duplicate = any(c["tool"] == name and c.get("origin") != "docs" and
                                json.dumps(c["args"], sort_keys=True) == json.dumps(args, sort_keys=True)
                                for c in calls)
                out = ({"error": "DUPLICATE", "message": "Đã gọi tool này với cùng tham số trong lượt này — dùng kết quả trước đó và trả lời người dùng ngay."}
                       if duplicate else call_tool(self.tb, name, args))
                calls.append(_call_record(name, args, out))
                if name in WRITE_TOOLS and isinstance(out, dict) and out.get("action_id"):
                    pending.append(out["action_id"])
                msgs.append({"role": "tool", "tool_call_id": tc.get("id", name),
                             "content": tool_message(out)})
        return {"answer": "Xin lỗi, tôi chưa hoàn tất được yêu cầu trong giới hạn số bước.",
                "tool_calls": calls, "pending_ids": pending}

    def confirm(self, action_id: str) -> dict:
        res = self.tb.confirm(action_id)
        if res.get("error") == "CHANGED":
            new_id = res["pending"]["action_id"]
            answer = ("Dữ liệu đã thay đổi kể từ lúc soạn nên chưa ghi gì. Thẻ mới: "
                      + res["pending"]["summary"] + " — bấm Xác nhận trên thẻ mới để thực hiện.")
            self.history += [{"role": "user", "content": "xác nhận"},
                             {"role": "assistant",
                              "content": f"[Thao tác {action_id} chưa thực thi: dữ liệu đã đổi, thẻ mới {new_id}]"}]
            return {"answer": answer, "result": res, "pending_ids": [new_id]}
        note = ("[HỆ THỐNG] Người dùng đã xác nhận thao tác " + action_id + ". Kết quả thực thi + kiểm chứng: "
                + json.dumps(llm_result(res), ensure_ascii=False, default=str)[:4000]
                + "\nHãy báo kết quả ngắn gọn cho người dùng (thành công/thất bại, trạng thái mới).")
        msg = self.llm.chat([self._system()] + self.history[-12:] + [{"role": "user", "content": note}])
        answer = (msg.get("content") or "").strip()
        status = "THÀNH CÔNG" if res.get("ok") else (
            "CHƯA THỰC HIỆN" if res.get("error") in ("STALE", "API") else "THẤT BẠI")
        self.history += [{"role": "user", "content": "xác nhận"},
                         {"role": "assistant", "content": f"[Đã thực thi thao tác {action_id}: {status}]"}]
        return {"answer": answer, "result": res, "pending_ids": []}


Agent._fake_action = staticmethod(fake_action)
