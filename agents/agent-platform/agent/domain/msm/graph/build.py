"""Dựng graph: START → context|decision, vòng ReAct, guard, answer."""
from __future__ import annotations

from agent_core.planning.spec import PlannerSpec
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from . import nodes
from .state import Ctx, State
from ..planner import SPEC


def _start(state: State) -> str:
    return "decision" if (state.get("input") or {}).get("type") in ("confirm", "cancel") else "context"


def _after_llm(state: State) -> str:
    msgs = state.get("msgs") or []
    return "tools" if (msgs and msgs[-1].get("tool_calls")) else "guard"


def _after_guard(state: State) -> str:
    return "llm" if state.get("msgs") else "answer"


def _after_decision(state: State) -> str:
    inp = state.get("input") or {}
    result = state.get("result")
    # result rỗng = thẻ còn hạn, chuyển sang thực thi; result có error (vd EXPIRED) = đã xử lý xong.
    if inp.get("type") == "cancel" and result is not None and not result.get("error"):
        return "continue_pending"
    return ("execute" if inp.get("type") == "confirm" and result is not None and not result.get("error")
            else END)


def _after_plan(state: State):
    workflow = state.get("workflow") or []
    return [Send("read_one", {"i": i, **step}) for i, step in enumerate(workflow)] if workflow else "llm"


def _after_outcomes(state: State) -> str:
    # Đọc xong thì gather tiêu thụ `reads`; sau tools thì `reads` đã rỗng → quay lại llm.
    return "gather" if state.get("reads") else "llm"


def _after_continue(state: State) -> str:
    parts = state.get("todo") or []
    if not any(p.get("status") == "pending" for p in parts):
        return END
    msgs = state.get("msgs") or []
    return "tools" if (msgs and msgs[-1].get("tool_calls")) else "answer"


def build_graph(checkpointer=None, planner: PlannerSpec | None = None):
    spec = planner or SPEC
    builder = StateGraph(State, context_schema=Ctx)
    builder.add_node("context", nodes.context)
    builder.add_node("route", nodes.route)
    builder.add_node("plan", nodes.plan)
    builder.add_node("decompose", nodes.decompose)
    builder.add_node("read_one", nodes.read_one)
    builder.add_node("outcomes", nodes.outcomes)
    builder.add_node("gather", nodes.gather)
    builder.add_node("llm", nodes.llm)
    builder.add_node("tools", nodes.tools)
    builder.add_node("guard", nodes.guard)
    builder.add_node("decision", nodes.decision)
    builder.add_node("execute", nodes.execute)
    builder.add_node("continue_pending", nodes.continue_pending)
    builder.add_node("answer", nodes.answer)
    builder.add_conditional_edges(START, _start, ["context", "decision"])
    builder.add_edge("context", "route")
    builder.add_edge("route", "plan")
    builder.add_edge("plan", "decompose")
    builder.add_conditional_edges("decompose", _after_plan, ["read_one", "llm"])
    builder.add_edge("read_one", "outcomes")
    builder.add_conditional_edges("outcomes", _after_outcomes, ["gather", "llm"])
    builder.add_edge("gather", "llm")
    builder.add_conditional_edges("llm", _after_llm, ["tools", "guard"])
    builder.add_edge("tools", "outcomes")
    builder.add_conditional_edges("guard", _after_guard, ["llm", "answer"])
    builder.add_edge("answer", END)
    builder.add_conditional_edges("decision", _after_decision, ["execute", "continue_pending", END])
    builder.add_edge("execute", "continue_pending")
    builder.add_conditional_edges("continue_pending", _after_continue, ["tools", "answer", END])
    graph = builder.compile(checkpointer=checkpointer)
    graph.planner = spec
    return graph
