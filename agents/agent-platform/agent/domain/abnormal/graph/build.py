"""Dựng và biên dịch LangGraph StateGraph cho Abnormal Agent."""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from ..client import AbnormalClient
from ..kb import KB
from ..llm import LLMClient
from .nodes import MAX_ITERATIONS, make_nodes
from .state import AgentState, Ctx


def after_llm(state: AgentState) -> str:
    """Xác định chạy tool hay chuyển sang guard."""
    if state.get("tool_calls") and state.get("iterations", 0) < MAX_ITERATIONS:
        return "tools"
    return "guard"


def after_guard(state: AgentState) -> str:
    """Sau guard: tin nhắn cuối là user (nudge) thì gọi lại LLM, không thì trả lời."""
    messages = state.get("messages") or []
    if messages and messages[-1].get("role") == "user":
        return "llm"
    return "answer"


def build_graph(
    client: AbnormalClient | None = None,
    kb: KB | None = None,
    llm: LLMClient | None = None,
    checkpointer=None,
):
    c = client or AbnormalClient()
    k = kb or KB()
    l = llm or LLMClient()

    context_node, llm_node, guard_node, tools_node, answer_node = make_nodes(c, k, l)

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
    builder.add_conditional_edges("guard", after_guard, ["llm", "answer"])
    builder.add_edge("answer", END)

    return builder.compile(checkpointer=checkpointer)
