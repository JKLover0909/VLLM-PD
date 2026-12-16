"""LangGraph wiring for the generic agent engine."""
from __future__ import annotations

from functools import partial

from langgraph.graph import END, START, StateGraph

from ..safety.guards import GuardRail
from ..state import Ctx, State
from ..tools.base import BaseToolbox
from . import nodes


def _start(state: State) -> str:
    return ("decision" if (state.get("input") or {}).get("type") in ("confirm", "cancel")
            else "prepare")


def _after_prepare(state: State) -> str:
    return "clarify" if state.get("coref_ask") else "agent"


def _after_agent(state: State) -> str:
    msgs = state.get("msgs") or []
    return "tools" if msgs and msgs[-1].get("tool_calls") else "guard"


def _after_guard(state: State) -> str:
    # A nudge re-seeds the message list; finalization clears it.
    return "agent" if state.get("msgs") else END


def _after_decision(state: State) -> str:
    inp = state.get("input") or {}
    result = state.get("result")
    return ("execute" if inp.get("type") == "confirm" and result is not None
            and not result.get("error") else END)


def build_agent_graph(toolbox: BaseToolbox, guardrail: GuardRail | None = None,
                      checkpointer=None):
    """Compile the generic turn graph.

    Args:
        toolbox: domain implementation of :class:`BaseToolbox`.
        guardrail: optional domain guardrail applied to the final answer.
        checkpointer: LangGraph checkpointer (see :func:`init_checkpointer`).
    """
    builder = StateGraph(State, context_schema=Ctx)
    builder.add_node("prepare", nodes.prepare_node)
    builder.add_node("agent", nodes.agent_node)
    builder.add_node("tools", nodes.tool_node)
    builder.add_node("guard", partial(nodes.safety_gate_node, guardrail=guardrail))
    builder.add_node("clarify", nodes.clarify_node)
    builder.add_node("decision", nodes.decision_node)
    builder.add_node("execute", nodes.execute_node)

    builder.add_conditional_edges(START, _start, ["prepare", "decision"])
    builder.add_conditional_edges("prepare", _after_prepare, ["agent", "clarify"])
    builder.add_conditional_edges("agent", _after_agent, ["tools", "guard"])
    builder.add_edge("tools", "agent")
    builder.add_conditional_edges("guard", _after_guard, ["agent", END])
    builder.add_edge("clarify", END)
    builder.add_conditional_edges("decision", _after_decision, ["execute", END])
    builder.add_edge("execute", END)
    return builder.compile(checkpointer=checkpointer)
