"""Domain-agnostic graph nodes.

The pipeline is a ReAct loop with a two-step confirmation path:

    prepare -> agent -> tools -> agent ... -> safety_gate -> END
    START -> decision -> execute -> END        (confirm)
    START -> decision -> END                   (cancel / expired)
    START -> prepare -> clarify -> END         (clarification required)

Every domain dependency arrives through ``Ctx`` (toolbox + LLM) or the optional
``GuardRail``; nothing here knows about a specific business domain.
"""
from __future__ import annotations

import datetime as dt
import json
import uuid
from typing import Any

from .. import config, streaming
from ..safety.gate import expires_at
from ..state import Ctx, State, dump_tb, load_tb

HISTORY_WINDOW = 12
ANSWER_WINDOW = 50


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def _user_text(state: State) -> str:
    return state.get("text") or (state.get("input") or {}).get("text") or ""


def _system_text(tb) -> str:
    prompt = getattr(tb, "system_prompt", None)
    if callable(prompt):
        prompt = prompt()
    return str(prompt or "").strip()


def _tool_schemas(tb) -> list[dict]:
    for attr in ("schemas", "tool_schemas", "SCHEMAS"):
        value = getattr(tb, attr, None)
        if value is None:
            continue
        return list(value() if callable(value) else value)
    return []


def _reset_turn() -> dict:
    """Per-turn channels; persistent channels (history, pending...) are untouched."""
    return {"text": "", "linked": [], "targets": [], "coref_ask": "", "used_active": False,
            "resolution_ids": [], "msgs": [], "tools_mode": "all", "step": 0, "calls": [],
            "pending_ids": [], "answer": "", "nudge_text": "", "retried": False, "result": None,
            "message_id": "", "reads": None, "workflow": [], "plan_ran": False, "plan_calls": 0,
            "doc_grounded": False, "has_docs": False, "fallback": False}


def _compact(answer: str) -> str:
    """Keep history short: first line, capped."""
    return (answer or "").strip().split("\n")[0][:240]


def _finalize(state: State, answer: str) -> dict:
    text = _user_text(state)
    history = list(state.get("history") or []) + [
        {"role": "user", "content": text},
        {"role": "assistant", "content": _compact(answer)},
    ]
    message_id = uuid.uuid4().hex
    answers = dict(state.get("answers") or {})
    answers[message_id] = {"question": text, "answer": answer,
                           "tool_calls": state.get("calls") or [], "ts": _now()}
    answers = dict(list(answers.items())[-ANSWER_WINDOW:])
    streaming.emit({"type": "answer", "text": answer})   # only place final text is emitted
    return {"answer": answer, "history": history, "answers": answers,
            "message_id": message_id, "msgs": []}


def _parse_args(tool_call: dict) -> dict:
    try:
        return json.loads(tool_call["function"].get("arguments") or "{}")
    except (json.JSONDecodeError, TypeError):
        return {}


def _tool_message(out: Any) -> str:
    if isinstance(out, dict) and out.get("message"):
        return str(out["message"])
    if isinstance(out, str):
        return out
    return json.dumps(out, ensure_ascii=False, default=str)


def _call_record(name: str, args: dict, out: Any) -> dict:
    return {"tool": name, "args": args,
            "error": out.get("error") if isinstance(out, dict) else None}


def prepare_node(state: State, runtime) -> dict:
    """Start an ask turn: reset per-turn channels and seed the LLM context."""
    tb = runtime.context.tb
    load_tb(tb, state)
    inp = state.get("input") or {}
    text = inp.get("text") or ""
    msgs: list[dict] = []
    system = _system_text(tb)
    if system:
        msgs.append({"role": "system", "content": system})
    c = runtime.context
    msg_ctx = (list(c.ctx_prefix)
               + (list(c.ctx) if c.ctx is not None else list(state.get("history") or [])[-HISTORY_WINDOW:]))
    user_msg = (c.ctx_note + "\n\n" + text) if c.ctx_note else text
    msgs.extend(msg_ctx)
    msgs.append({"role": "user", "content": user_msg})
    return {**_reset_turn(), "text": text, "msgs": msgs,
            "coref_ask": inp.get("clarify") or ""}


def agent_node(state: State, runtime) -> dict:
    """One LLM call with the toolbox's tool schemas bound."""
    step = state.get("step") or 0
    if step >= config.AGENT_MAX_STEPS:
        return {"answer": "The request could not be completed within the step limit."}
    msgs = list(state.get("msgs") or [])
    if not msgs:
        msgs = [{"role": "user", "content": _user_text(state)}]
    streaming.emit({"type": "llm_wait", "step": step})
    message = runtime.context.llm.chat(msgs, _tool_schemas(runtime.context.tb))
    tool_calls = message.get("tool_calls") or []
    if not tool_calls:
        return {"answer": (message.get("content") or "").strip()}
    assistant = {"role": "assistant", "content": message.get("content") or "",
                 "tool_calls": tool_calls}
    return {"msgs": msgs + [assistant]}


def tool_node(state: State, runtime) -> dict:
    """Dispatch the pending tool calls through ``BaseToolbox.call``."""
    tb = runtime.context.tb
    msgs = list(state.get("msgs") or [])
    calls = list(state.get("calls") or [])
    pending_ids = list(state.get("pending_ids") or [])
    if not msgs:
        return {"step": (state.get("step") or 0) + 1}
    for tool_call in msgs[-1].get("tool_calls") or []:
        name = tool_call["function"]["name"]
        args = _parse_args(tool_call)
        streaming.emit({"type": "tool_start", "tool": name,
                        "label": streaming.step_label(name, args)})
        try:
            out = tb.call(name, args)
        except streaming.Cancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - a tool failure is data for the LLM
            out = {"error": "INTERNAL", "message": str(exc)[:300]}
        record = _call_record(name, args, out)
        calls.append(record)
        streaming.emit({"type": "tool_end", "tool": name, "error": record["error"]})
        if isinstance(out, dict) and out.get("action_id"):
            pending_ids.append(out["action_id"])
        msgs.append({"role": "tool", "tool_call_id": tool_call.get("id", name),
                     "content": _tool_message(out)})
    return {"msgs": msgs, "calls": calls, "pending_ids": pending_ids,
            "step": (state.get("step") or 0) + 1, **dump_tb(tb)}


def safety_gate_node(state: State, runtime, guardrail=None) -> dict:
    """Final answer guard: retry once on a nudge, otherwise finalize the turn."""
    answer = state.get("answer") or ""
    inp = state.get("input") or {}
    if guardrail is not None and inp.get("type", "ask") == "ask":
        nudge = guardrail.should_nudge(dict(state))
        if nudge and not state.get("retried"):
            msgs = list(state.get("msgs") or [])
            msgs.append({"role": "user", "content": str(nudge)})
            return {"msgs": msgs, "retried": True}
        replacement = guardrail.check_turn_guard(_user_text(state), dict(state))
        if replacement is not None:
            answer = replacement
    return _finalize(state, answer)


def clarify_node(state: State, runtime) -> dict:
    """Terminate the turn with the clarification question."""
    return _finalize(state, state.get("coref_ask") or "")


def _expired(action) -> bool:
    try:
        return dt.datetime.now() > dt.datetime.fromisoformat(expires_at(action.created))
    except (TypeError, ValueError):
        return False


def decision_node(state: State, runtime) -> dict:
    """Validate a confirmation and move the card ``pending -> inflight``."""
    tb = runtime.context.tb
    load_tb(tb, state)
    inp = state.get("input") or {}
    action_id = inp.get("action_id")
    reset = _reset_turn()
    if not action_id or action_id not in tb.pending:
        return {**reset, "result": None, "answer": "", **dump_tb(tb)}
    if inp.get("type") == "cancel":
        tb.pending.pop(action_id, None)
        return {**reset, "result": {"ok": True}, "answer": "Action cancelled.", **dump_tb(tb)}
    if _expired(tb.pending[action_id]):
        tb.pending.pop(action_id, None)
        return {**reset, "result": {"ok": False, "error": "EXPIRED"},
                "answer": "Action expired; nothing was executed.", **dump_tb(tb)}
    # Move to the durable inflight channel before writing, so a crash mid-write
    # can never leave the card looking confirmable again.
    tb.inflight[action_id] = tb.pending.pop(action_id)
    return {**reset, "result": {}, **dump_tb(tb)}


def _result_answer(result: dict) -> str:
    if result.get("error") == "CHANGED":
        pending = result.get("pending") or {}
        new_id = pending.get("action_id") or (pending.get("preview") or {}).get("action_id") or ""
        return ("Data changed since the action was prepared; nothing was written."
                + (f" New card: {new_id}." if new_id else ""))
    if result.get("ok"):
        return "Done."
    message = str(result.get("message") or "").strip()
    error = result.get("error") or "unknown"
    return f"Action failed ({error})." + (f" {message[:300]}" if message else "")


def execute_node(state: State, runtime) -> dict:
    """Execute the confirmed card through ``BaseToolbox.confirm``."""
    tb = runtime.context.tb
    action_id = (state.get("input") or {}).get("action_id")
    action = tb.inflight.get(action_id)
    if action is not None:                 # confirm() consumes from pending
        tb.pending[action_id] = action
    try:
        result = tb.confirm(action_id)
    except Exception as exc:  # noqa: BLE001 - the card already left pending: report, never raise
        result = {"ok": False, "error": "INTERNAL", "message": str(exc)[:300]}
    finally:
        tb.inflight.pop(action_id, None)
    pending_ids: list[str] = []
    if result.get("error") == "CHANGED":
        pending = result.get("pending") or {}
        new_id = pending.get("action_id") or (pending.get("preview") or {}).get("action_id")
        if new_id:
            pending_ids = [new_id]
    answer = _result_answer(result)
    history = list(state.get("history") or []) + [
        {"role": "user", "content": f"confirm {action_id}"},
        {"role": "assistant", "content": _compact(answer)},
    ]
    streaming.emit({"type": "answer", "text": answer})
    return {"answer": answer, "result": result, "pending_ids": pending_ids,
            "history": history, **dump_tb(tb)}


__all__ = ["prepare_node", "agent_node", "tool_node", "safety_gate_node",
           "clarify_node", "decision_node", "execute_node", "Ctx", "State"]
