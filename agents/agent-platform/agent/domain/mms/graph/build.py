"""Build the MMS LangGraph."""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from ..client import MmsViewClient
from ..llm import LLMClient
from .nodes import MAX_ITERATIONS, make_nodes
from .state import AgentState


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
    client: MmsViewClient | None = None,
    llm: LLMClient | None = None,
    checkpointer=None,
):
    c = client or MmsViewClient()
    l = llm or LLMClient()

    context_node, llm_node, tools_node, guard_node, answer_node = make_nodes(c, l)

    builder = StateGraph(AgentState)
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
