from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e import service as service_mod
from domain.fivem1e.service import Fivem1eService
from fivem1e_fakes import FakeClient, ScriptedLLM


def test_graph_cache_is_bounded_and_keeps_recent_clients():
    svc = Fivem1eService(llm=ScriptedLLM([{"content": "ok", "tool_calls": []}]), checkpointer=MemorySaver())
    first = FakeClient(token="tok-0")
    graph0 = svc.get_graph_for_client(first)
    for i in range(1, service_mod.MAX_GRAPHS + 5):
        svc.get_graph_for_client(FakeClient(token=f"tok-{i}"))
        svc.get_graph_for_client(first)          # keep tok-0 recently used

    assert len(svc._graphs) == service_mod.MAX_GRAPHS
    assert svc.get_graph_for_client(first) is graph0
    assert "tok-1" not in svc._graphs
