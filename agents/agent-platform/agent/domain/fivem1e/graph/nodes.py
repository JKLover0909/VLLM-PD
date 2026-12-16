"""Nodes and guardrails for the 5M1E LangGraph."""
from __future__ import annotations

import inspect
import json
from typing import Any, Optional

from langgraph.runtime import Runtime

from agent_core import routing
from agent_core.audit.trace import log

from ..client import Fivem1eApiError, Fivem1eAuthError, Fivem1eClient
from .. import views as view_store
from ..compact import compact_tool_message
from ..context import (
    carried_hint,
    next_entities,
    next_scope,
    report_ids_from_output,
    with_followup_hint,
    with_scope_hint,
)
from ..guards import (
    FALLBACK_NO_DATA,
    blank_nudge_text,
    guard_action,
    nudge_text,
    needs_data,
    preferred_report_tool,
    report_id,
)
from ..intents import MAX_COUNT_CALLS, applies_scope, as_tool_calls, names_own_scope, plan_tool_calls
from ..llm import LLMClient
from ..pills import build_pills
from ..prompts import PROFILE_HINT, SYSTEM_PROMPT
from ..streaming import Cancelled, cancelled, emit, step_label
from ..text import fold
from ..tools.registry import TOOLS, get_llm_tools_schema
from .state import AgentState, Ctx

MAX_ITERATIONS = 6
HISTORY_TURNS = 12
MAX_SEEN_IDS = 200
MAX_CALLS_PER_ROUND = 6

# Structured tool errors the model must relay to the user (ask again / fix the filter).
RELAYED_ERRORS = frozenset({"AMBIGUOUS_FILTER", "BAD_ARGS"})
TOO_MANY_CALLS = {
    "error": "TOO_MANY_CALLS",
    "message": (
        "Mỗi lượt tối đa 6 lệnh gọi tool, không gọi lại cùng tham số. "
        "Dùng count_reports với bộ lọc để đếm theo nhóm trong một lần gọi."
    ),
}


def _grounded(call: dict[str, Any]) -> bool:
    """A call whose result the answer may rest on: success, or a structured error to relay."""
    result = call.get("result")
    return not (isinstance(result, dict) and "error" in result) or result["error"] in RELAYED_ERRORS


def _turn_user(msgs: list[dict[str, Any]]) -> str:
    """Content of the current turn's user message; the guard's nudge message is skipped."""
    nudges = (nudge_text(), blank_nudge_text())
    return next(
        (
            m.get("content") or ""
            for m in reversed(msgs)
            if m.get("role") == "user" and m.get("content") not in nudges
        ),
        "",
    )


def make_nodes(client: Fivem1eClient, llm: LLMClient, kb: Any | None = None):
    schemas = get_llm_tools_schema()

    def _system_prompt() -> str:
        """C15: system prompt with the signed-in user's division as soft context.

        The profile is fetched lazily, once per client; a failed read never blocks a turn and
        the hint line is omitted. FakeClient in tests has no profile and gets no hint.
        """
        profile = getattr(client, "profile", None)
        if profile is None:
            fetch = getattr(client, "fetch_profile", None)
            if fetch is not None:
                try:
                    profile = fetch()
                except Exception:  # noqa: BLE001 - soft context only
                    profile = None
        division = str((profile or {}).get("divisionName") or "")
        return f"{SYSTEM_PROMPT}\n{PROFILE_HINT.format(division=division)}" if division else SYSTEM_PROMPT

    def _chat(messages: list[dict[str, Any]]) -> dict[str, Any]:
        if cancelled():
            raise Cancelled()
        return llm.chat(messages=messages, tools=schemas)

    def _execute(
        tool_calls: list[dict[str, Any]],
        msgs: list[dict[str, Any]],
        executed: list[dict[str, Any]],
        views: list[dict[str, Any]],
    ) -> None:
        """Run tool calls; append cleaned results to ``executed``, views to ``views``, tool messages to ``msgs``.

        ``_view``/``_llm`` are popped from a dict result before anything else sees it: the view goes only
        to ``views`` (the caller passes them to ``view_store.collect``), and only for a result without
        ``"error"``. ``_llm``, when present, is the model's tool message instead of the compact result.
        """
        for call in tool_calls:
            if cancelled():
                raise Cancelled()
            function = call.get("function") or {}
            name = function.get("name")
            call_id = call.get("id") or f"call_{name}"
            raw_args = function.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except Exception:
                args = {}

            emit({"type": "tool_start", "tool": name or "tool", "args": args})
            tool_def: Optional[dict[str, Any]] = TOOLS.get(name)
            if not tool_def:
                result: Any = {"error": f"Tool '{name}' không tồn tại"}
            else:
                kwargs = dict(args)
                signature = inspect.signature(tool_def["fn"])
                if "client" in signature.parameters:
                    kwargs["client"] = client
                if "kb" in signature.parameters:
                    kwargs["kb"] = kb
                try:
                    result = tool_def["fn"](**kwargs)
                except Fivem1eApiError as exc:
                    # Auth/backend failure ends the turn: ask_stream maps it to error AUTH/API.
                    code = "AUTH" if isinstance(exc, Fivem1eAuthError) else "API"
                    emit({"type": "tool_end", "tool": name or "tool", "output": {"error": code}})
                    raise
                except Exception as exc:  # noqa: BLE001
                    result = {"error": f"Lỗi khi thực thi tool '{name}': {exc}"}

            llm_text = None
            if isinstance(result, dict):
                view = result.pop("_view", None)
                llm_part = result.pop("_llm", None)
                if llm_part is not None:
                    llm_text = json.dumps(llm_part, ensure_ascii=False, default=str)
                if isinstance(view, dict) and "error" not in result:
                    views.append(view)
            executed.append({"tool": name, "args": args, "result": result})
            emit({"type": "tool_end", "tool": name or "tool", "output": result})
            msgs.append({
                "role": "tool",
                "tool_call_id": call_id,
                "name": name,
                "content": llm_text if llm_text is not None else compact_tool_message(name or "", result),
            })

    def context_node(state: AgentState, runtime: Runtime[Ctx]) -> dict[str, Any]:
        incoming = list(state.get("messages") or [])
        question = next(
            (m.get("content") or "" for m in reversed(incoming) if m.get("role") == "user"),
            "",
        )
        c = runtime.context or Ctx()
        history = c.ctx_prefix + (
            c.ctx
            if c.ctx is not None
            else [
                dict(message)
                for message in (state.get("history") or [])
                if message.get("role") in ("user", "assistant")
            ][-HISTORY_TURNS:]
        )
        entities = list(state.get("entities") or [])
        user_content, ask = with_followup_hint(question, entities)
        plan = routing.finalize(
            plan_tool_calls(question, entities, scope=state.get("scope")),
            allowed=frozenset(TOOLS),
            max_calls=MAX_COUNT_CALLS,
        )
        if plan.rejected:
            log(
                "fivem1e.route.rejected",
                planned=[c.tool for c in plan.calls],
                rejected=[[c.tool, reason] for c, reason in plan.rejected],
            )
        planned = plan.calls
        if (
            not planned
            and user_content == question
            and needs_data(question)
            and not report_id(question)
            and not names_own_scope(fold(question))
        ):
            user_content = with_scope_hint(question, state.get("scope"))
        elif planned and applies_scope(question, state.get("scope"), entities):
            user_content = f"{question}\n{carried_hint(state.get('scope') or {})}"
        msgs = (
            [{"role": "system", "content": _system_prompt()}]
            + history
            + [{"role": "user", "content": user_content}]
        )
        emit({"type": "plan", "steps": ["tra cứu báo cáo", "trả lời"]})
        executed: list[dict[str, Any]] = []
        if planned:
            ids = [f"call_route_{i}_{spec.tool}" for i, spec in enumerate(planned)]
            replies: list[dict[str, Any]] = []
            routed: list[dict[str, Any]] = []
            routed_views: list[dict[str, Any]] = []
            _execute(routing.tool_calls(planned, ids), replies, routed, routed_views)
            if not any(isinstance(c["result"], dict) and "error" in c["result"] for c in routed):
                msgs += routing.exchange(planned, ids, [m["content"] for m in replies], batched=True, with_name=True)
                executed = routed
                for view in routed_views:
                    view_store.collect(view)
        return {
            "messages": msgs,
            "question": question,
            "answer": "",
            "iterations": 0,
            "tool_calls": [],
            "executed_tools": executed,
            "retried": False,
            "forced": False,
            "followup_ask": ask,
        }

    def llm_node(state: AgentState) -> dict[str, Any]:
        msgs = list(state.get("messages") or [])
        emit({"type": "llm_wait", "step": state.get("iterations", 0)})

        response = _chat(msgs)
        content = response.get("content") or ""
        tool_calls = response.get("tool_calls") or []

        assistant: dict[str, Any] = {"role": "assistant"}
        if content.strip():
            assistant["content"] = content
        if tool_calls:
            assistant["tool_calls"] = tool_calls

        return {
            "messages": msgs + ([assistant] if len(assistant) > 1 else []),
            "tool_calls": tool_calls,
            "executed_tools": state.get("executed_tools") or [],
            "answer": content if not tool_calls else (state.get("answer") or ""),
        }

    def tools_node(state: AgentState) -> dict[str, Any]:
        tool_calls = state.get("tool_calls") or []
        msgs = list(state.get("messages") or [])
        executed = list(state.get("executed_tools") or [])
        iterations = state.get("iterations", 0) + 1

        seen = {
            routing.CallSpec(str(c.get("tool") or ""), dict(c.get("args") or {})).key()
            for c in executed
            if not (isinstance(c.get("result"), dict) and "error" in c["result"])
        }
        _, refused = routing.cap_round(tool_calls, seen=seen, limit=MAX_CALLS_PER_ROUND)
        refused_ids = {id(call) for call in refused}
        for call in tool_calls:
            if id(call) not in refused_ids:
                found: list[dict[str, Any]] = []
                _execute([call], msgs, executed, found)
                for view in found:
                    view_store.collect(view)
                continue
            name = (call.get("function") or {}).get("name")
            msgs.append({
                "role": "tool",
                "tool_call_id": call.get("id") or f"call_{name}",
                "name": name,
                "content": json.dumps(TOO_MANY_CALLS, ensure_ascii=False),
            })

        return {
            "messages": msgs,
            "tool_calls": [],
            "executed_tools": executed,
            "iterations": iterations,
        }

    def guard_node(state: AgentState, runtime: Runtime[Ctx]) -> dict[str, Any]:
        if state.get("tool_calls"):
            # after_llm reached MAX_ITERATIONS with calls still pending: the model wrote no answer.
            return {"answer": FALLBACK_NO_DATA, "tool_calls": []}
        msgs = list(state.get("messages") or [])
        last_user = _turn_user(msgs)
        tools_ran = any(_grounded(c) for c in state.get("executed_tools") or [])
        known = {i.upper() for i in list(state.get("entities") or []) + list(state.get("seen_ids") or [])}
        c = runtime.context or Ctx()
        source = view_store.condense_source(state.get("executed_tools") or []) if c.views_delivered else None
        view_ids = frozenset(str(r.get("report_id") or "").upper() for r in (source or {}).get("reports", []))
        action = guard_action(
            last_user,
            state.get("answer") or "",
            tools_ran=tools_ran,
            retried=bool(state.get("retried")),
            followup_ask=bool(state.get("followup_ask")),
            known_ids=frozenset(known),
            condense_ok=source is not None,
            view_ids=view_ids,
        )
        base = msgs[:-1] if msgs and msgs[-1].get("role") == "assistant" else msgs
        if action == "force_tool":
            rid = report_id(last_user)
            name = preferred_report_tool(last_user)
            forced = {
                "id": f"call_guard_{name}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps({"report_id": rid}, ensure_ascii=False),
                },
            }
            return {
                "messages": base + [{"role": "assistant", "tool_calls": [forced]}],
                "tool_calls": [forced],
                "answer": "",
            }
        if action == "nudge":
            # Qwen's chat template allows only one system message, at the beginning:
            # the nudge is a user message at the end, as in MSM (domain/msm/graph/nodes.py:380-382).
            text = blank_nudge_text() if tools_ran and not (state.get("answer") or "").strip() else nudge_text()
            retry = base + [{"role": "user", "content": text}]
            return {"messages": retry, "retried": True, "tool_calls": [], "answer": ""}
        if action == "fallback":
            planned = (
                [] if state.get("forced")
                else plan_tool_calls(state.get("question") or "", list(state.get("entities") or []), broad=True)
            )
            if planned:
                calls = as_tool_calls(planned, "guard")
                return {
                    "messages": base + [{"role": "assistant", "content": "", "tool_calls": calls}],
                    "tool_calls": calls,
                    "forced": True,
                    "answer": "",
                }
            # The closing assistant message makes after_guard route to answer, not back to llm.
            return {
                "messages": base + [{"role": "assistant", "content": FALLBACK_NO_DATA}],
                "answer": FALLBACK_NO_DATA,
                "tool_calls": [],
            }
        if action == "condense":
            # Same shape as the final fallback: closing assistant message, so after_guard
            # (build.py:18-24) goes to answer. No new LLM round; executed_tools, tool_end events
            # and the collected views are untouched.
            text = view_store.condensed_answer(source)
            return {"messages": base + [{"role": "assistant", "content": text}], "answer": text, "tool_calls": []}
        return {"tool_calls": []}

    def answer_node(state: AgentState) -> dict[str, Any]:
        if cancelled():
            raise Cancelled()
        executed = state.get("executed_tools") or []
        answer = state.get("answer") or ""
        steps = [step_label(call.get("tool") or "") for call in executed]
        pills = build_pills(executed)
        emit({"type": "answer", "text": answer, "tool_calls": executed, "steps": steps, "pills": pills})
        out: dict[str, Any] = {
            "answer": answer,
            "steps": steps,
            "tool_calls": executed,
            "messages": [],
            "pills": pills,
        }
        new_ids = next_entities(executed)
        if new_ids is not None:
            out["entities"] = new_ids
        seen = list(state.get("seen_ids") or [])
        for call in executed:
            for rid in report_ids_from_output(call.get("result")):
                if rid in seen:
                    seen.remove(rid)
                seen.append(rid)
        if executed:
            out["seen_ids"] = seen[-MAX_SEEN_IDS:]
            scope = next_scope(executed)
            if scope is not None:
                out["scope"] = scope
        return out

    return context_node, llm_node, tools_node, guard_node, answer_node
