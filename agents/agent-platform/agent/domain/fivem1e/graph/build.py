"""Build the 5M1E LangGraph."""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from ..client import Fivem1eClient
from ..llm import LLMClient
from .nodes import MAX_ITERATIONS, make_nodes
from .state import AgentState, Ctx


def after_llm(state: AgentState) -> str:
    if state.get("tool_calls") and state.get("iterations", 0) < MAX_ITERATIONS:
        return "tools"
    return "guard"


def after_guard(state: AgentState) -> str:
    if state.get("tool_calls"):
        return "tools"
    messages = state.get("messages") or []
    if messages and messages[-1].get("role") == "user":
        return "llm"
    return "answer"


def build_graph(
    client: Fivem1eClient | None = None,
    llm: LLMClient | None = None,
    checkpointer=None,
    kb=None,
):
    c = client or Fivem1eClient()
    l = llm or LLMClient()

    context_node, llm_node, tools_node, guard_node, answer_node = make_nodes(c, l, kb)

    builder = StateGraph(AgentState, context_schema=Ctx)
    builder.add_node("context", context_node)
    builder.add_node("llm", llm_node)
    builder.add_node("tools", tools_node)
    builder.add_node("guard", guard_node)
    builder.add_node("answer", answer_node)

    builder.add_edge(START, "context")
    builder.add_edge("context", "llm")
    builder.add_conditional_edges("llm", after_llm, ["tools", "guard"])
    builder.add_edge("tools", "llm")
    builder.add_conditional_edges("guard", after_guard, ["tools", "llm", "answer"])
    builder.add_edge("answer", END)

    return builder.compile(checkpointer=checkpointer)
