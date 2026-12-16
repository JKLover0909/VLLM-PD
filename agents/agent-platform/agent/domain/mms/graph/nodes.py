"""Nodes and guardrails for the MMS LangGraph (phase 1 simplifications vs fivem1e:
no transcript store, views/pills, entities/scope/followup machinery or ctx store)."""
from __future__ import annotations

import inspect
import json
from datetime import date, datetime
from typing import Any, Optional

from agent_core import routing

from .. import guards
from ..client import Anchor, MmsViewClient
from ..llm import LLMClient
from ..prompts import SYSTEM_PROMPT, data_context, language_context, normalize_language
from ..streaming import Cancelled, cancelled, emit, step_label
from ..tools import read as _read_tools  # noqa: F401 - registers the read tools in TOOLS
from ..tools.registry import TOOLS, get_llm_tools_schema
from .state import AgentState

MAX_ITERATIONS = 6
HISTORY_TURNS = 12
MAX_CALLS_PER_ROUND = 6

FALLBACK_NO_DATA = (
    "Hệ thống chưa lấy được số liệu cho câu hỏi này nên không đưa ra số liệu. "
    "Bạn thử hỏi lại sau nhé."
)
NUDGE_TEXT = (
    "[HỆ THỐNG] Hãy dùng công cụ tra cứu dữ liệu MMS trước khi trả lời số liệu "
    "(get_downtime, get_output_and_oee, get_availability, get_monitor, get_pm_tasks, get_pm_overdue, "
    "get_pm_completion, get_work_orders, get_material_usage, search_machines, "
    "get_machine_current_state). Không trả lời số liệu bằng kiến thức tự suy đoán."
)
TOO_MANY_CALLS = {
    "error": "TOO_MANY_CALLS",
    "message": (
        "Mỗi lượt tối đa 6 lệnh gọi tool, không gọi lại cùng tham số. "
        "Hãy thu hẹp bộ lọc và gọi lại ít lệnh hơn."
    ),
}
OVERDUE_ALREADY_DONE = {
    "error": "ALREADY_CALLED",
    "message": (
        "get_pm_overdue đã trả kết quả tổng hợp trong lượt này; "
        "hãy trả lời ngay từ kết quả đó, không gọi lại tool này."
    ),
}


def _system(anchor: Anchor | None) -> str:
    return f"{SYSTEM_PROMPT}\n{data_context(anchor)}" if anchor is not None else SYSTEM_PROMPT


def make_nodes(client: MmsViewClient, llm: LLMClient):
    schemas = get_llm_tools_schema()

    def _anchor_from_state(state: AgentState) -> Anchor | None:
        """Freshness anchor: the client's retained anchor, else the ISO strings in state."""
        anchor = getattr(client, "last_anchor", None)
        if anchor is not None:
            return anchor
        anchor_at = state.get("anchor_at") or ""
        if not anchor_at:
            return None
        try:
            data_max_at = datetime.fromisoformat(anchor_at)
        except ValueError:
            return None
        anchor_date = state.get("anchor_date") or ""
        try:
            as_of = date.fromisoformat(anchor_date) if anchor_date else data_max_at.date()
        except ValueError:
            as_of = data_max_at.date()
        return Anchor(as_of_date=as_of, data_max_at=data_max_at, extracted_at=None)

    def _chat(messages: list[dict[str, Any]]) -> dict[str, Any]:
        if cancelled():
            raise Cancelled()
        return llm.chat(messages=messages, tools=schemas)

    def _execute(
        tool_calls: list[dict[str, Any]],
        msgs: list[dict[str, Any]],
        executed: list[dict[str, Any]],
    ) -> None:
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
                try:
                    result = tool_def["fn"](**kwargs)
                except Exception as exc:  # noqa: BLE001 - tools map API errors; unexpected ones land here
                    result = {"error": f"Lỗi khi thực thi tool '{name}': {exc}"}

            executed.append({"tool": name, "args": args, "result": result})
            emit({"type": "tool_end", "tool": name or "tool", "output": result})
            msgs.append({
                "role": "tool",
                "tool_call_id": call_id,
                "name": name,
                "content": json.dumps(result, ensure_ascii=False, default=str),
            })

    def context_node(state: AgentState) -> dict[str, Any]:
        incoming = list(state.get("messages") or [])
        question = next(
            (m.get("content") or "" for m in reversed(incoming) if m.get("role") == "user"),
            "",
        )
        history = [
            dict(message)
            for message in (state.get("history") or [])
            if message.get("role") in ("user", "assistant")
        ][-HISTORY_TURNS:]
        anchor: Anchor | None = None
        unavailable = False
        try:
            anchor = client.get_anchor()
        except Exception:  # noqa: BLE001 - views API down: fall back to the retained anchor
            anchor = getattr(client, "last_anchor", None)
            unavailable = True
        lang = normalize_language(state.get("ui_language"))
        msgs = (
            [{"role": "system", "content": _system(anchor) + language_context(lang)}]
            + history
            + [{"role": "user", "content": question}]
        )
        emit({"type": "plan", "steps": ["tra cứu dữ liệu", "trả lời"]})
        return {
            "messages": msgs,
            "question": question,
            "answer": "",
            "iterations": 0,
            "tool_calls": [],
            "executed_tools": [],
            "retried": False,
            "steps": [],
            "anchor_at": anchor.data_max_at.isoformat() if anchor is not None else "",
            "anchor_date": anchor.as_of_date.isoformat() if anchor is not None else "",
            "tool_unavailable": unavailable,
            "ui_language": lang,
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
                name = (call.get("function") or {}).get("name")
                if name == "get_pm_overdue" and any(
                    c.get("tool") == "get_pm_overdue"
                    and isinstance(c.get("result"), dict)
                    and "error" not in c["result"]
                    and not c["result"].get("unavailable")
                    and c["result"].get("found") is True
                    for c in executed
                ):
                    msgs.append({
                        "role": "tool",
                        "tool_call_id": call.get("id") or f"call_{name}",
                        "name": name,
                        "content": json.dumps(OVERDUE_ALREADY_DONE, ensure_ascii=False),
                    })
                    continue
                _execute([call], msgs, executed)
                continue
            name = (call.get("function") or {}).get("name")
            msgs.append({
                "role": "tool",
                "tool_call_id": call.get("id") or f"call_{name}",
                "name": name,
                "content": json.dumps(TOO_MANY_CALLS, ensure_ascii=False),
            })

        tool_unavailable = bool(state.get("tool_unavailable")) or any(
            isinstance(c.get("result"), dict) and c["result"].get("unavailable")
            for c in executed
        )
        return {
            "messages": msgs,
            "tool_calls": [],
            "executed_tools": executed,
            "iterations": iterations,
            "tool_unavailable": tool_unavailable,
        }

    def guard_node(state: AgentState) -> dict[str, Any]:
        if state.get("tool_calls"):
            # after_llm reached MAX_ITERATIONS with calls still pending: the model wrote no answer.
            return {"answer": FALLBACK_NO_DATA, "tool_calls": []}
        executed = state.get("executed_tools") or []
        answer = state.get("answer") or ""
        msgs = list(state.get("messages") or [])
        base = msgs[:-1] if msgs and msgs[-1].get("role") == "assistant" else msgs
        if not state.get("retried") and (not executed or not answer.strip()):
            # Simplified guard: no tool this turn (or a blank answer) is nudged once;
            # the second pass (retried) is allowed through to answer_node.
            return {
                "messages": base + [{"role": "user", "content": NUDGE_TEXT}],
                "retried": True,
                "tool_calls": [],
                "answer": "",
            }
        if not answer.strip():
            # Closing assistant message makes after_guard route to answer, not back to llm.
            return {
                "messages": base + [{"role": "assistant", "content": FALLBACK_NO_DATA}],
                "answer": FALLBACK_NO_DATA,
                "tool_calls": [],
            }
        return {"tool_calls": []}

    def answer_node(state: AgentState) -> dict[str, Any]:
        if cancelled():
            raise Cancelled()
        executed = state.get("executed_tools") or []
        answer = state.get("answer") or ""
        anchor = _anchor_from_state(state)
        lang = normalize_language(state.get("ui_language"))
        answer = guards.strip_model_name(answer)
        if answer.strip():
            answer = guards.ensure_freshness(answer, anchor, lang)
        unavailable = bool(state.get("tool_unavailable")) or any(
            isinstance(c.get("result"), dict) and c["result"].get("unavailable")
            for c in executed
        )
        answer = guards.ensure_unavailable_note(answer, unavailable, lang)
        steps = [step_label(call.get("tool") or "") for call in executed]
        emit({"type": "answer", "text": answer, "tool_calls": executed, "steps": steps})
        history = list(state.get("history") or [])
        question = state.get("question") or ""
        if question:
            history = (
                history
                + [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
            )[-24:]
        return {
            "answer": answer,
            "steps": steps,
            "tool_calls": executed,
            "messages": [],
            "history": history,
        }

    return context_node, llm_node, tools_node, guard_node, answer_node
