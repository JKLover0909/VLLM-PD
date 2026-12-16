"""C15: the signed-in user's division surfaces as a soft prompt hint, never a hard filter."""
from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e.service import Fivem1eService
from fivem1e_fakes import FakeClient, ScriptedLLM


def _say(text: str) -> dict:
    return {"content": text, "tool_calls": []}


class DivisionClient(FakeClient):
    profile = {"fullName": "Trần Thị B", "divisionName": "MA"}

    def __init__(self):
        # own token: the service caches one graph per client token
        super().__init__(token="tok-division")

    def fetch_profile(self, force: bool = False) -> dict:
        return dict(self.profile)


class BrokenProfileClient(FakeClient):
    def fetch_profile(self, force: bool = False) -> dict:
        raise RuntimeError("profile read failed")


def test_division_hint_in_system_prompt_only_when_profile_exists():
    llm = ScriptedLLM([_say("Chào bạn."), _say("Chào bạn.")])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    svc.ask(FakeClient(), "u:p1", "Xin chào")
    svc.ask(DivisionClient(), "u:p2", "Xin chào")

    assert "Người dùng thuộc bộ phận" not in llm.calls[0]["messages"][0]["content"]
    system = llm.calls[1]["messages"][0]["content"]
    assert "bộ phận MA" in system
    assert 'ghi rõ "theo bộ phận MA"' in system
    assert "Không lọc ngầm" in system
    assert "Trần Thị B" not in system


def test_profile_fetch_failure_keeps_prompt_clean():
    llm = ScriptedLLM([_say("Chào bạn.")])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    svc.ask(BrokenProfileClient(), "u:p3", "Xin chào")

    assert "Người dùng thuộc bộ phận" not in llm.calls[0]["messages"][0]["content"]
