"""017 stream B: prefix màn hình hiện tại chỉ phụ thuộc `page`; bỏ prefix không đổi quyết định."""
import pytest

from conftest import _tables
from fakes import FakeClient, FakeLLM
from domain.msm import config, guards
from domain.msm.service import AgentService
from domain.msm.tools import selection

SAMPLES = [
    "mở kế hoạch msa",
    "tạo máy mới",
    "đổi tên máy AGENT-T01 thành TestNew",
    "làm sao để nhập hiệu chuẩn?",
    "AGENT-T01",
    "",
]

def _answer(content):
    return {"content": content, "tool_calls": []}

@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")

@pytest.fixture(autouse=True)
def _audit(monkeypatch):
    from domain.msm import toolbox
    monkeypatch.setattr(toolbox, "audit", lambda *a, **k: None)

def _service(tmp_path, script, made=None):
    def factory():
        llm = FakeLLM(script)
        if made is not None:
            made.append(llm)
        return llm
    return AgentService(engine="graph", db_path=tmp_path / "threads.sqlite",
                        kb=object(), llm_factory=factory)

def test_prefix_without_machine(tmp_path):
    made = []
    svc = _service(tmp_path, [_answer("Chào bạn.")], made)
    svc.ask(FakeClient(_tables(), username="admin"), "admin:p1", "xin chào", page="msm-machine-list")
    assert made[0].calls[0]["messages"][-1]["content"].startswith(
        "[Màn hình hiện tại: msm-machine-list]\n")

def test_prefix_with_machine_keeps_old_format(tmp_path):
    made = []
    svc = _service(tmp_path, [_answer("Chào bạn.")], made)
    svc.ask(FakeClient(_tables(), username="admin"), "admin:p2", "xin chào",
            page="msm-machine-detail", machine_id="AGENT-T01")
    assert made[0].calls[0]["messages"][-1]["content"].startswith(
        "[Màn hình hiện tại: msm-machine-detail — máy đang mở: AGENT-T01]\n")

@pytest.mark.parametrize("text", SAMPLES)
def test_strip_restores_text_and_decisions(text):
    prefixed = f"[Màn hình hiện tại: msm-machine-list]\n{text}"
    stripped = guards.strip_screen_prefix(prefixed)
    assert stripped == text
    assert bool(selection.NAV_INTENT_RE.search(stripped)) == bool(selection.NAV_INTENT_RE.search(text))
    assert guards.is_create_intent(stripped) == guards.is_create_intent(text)
    assert selection.select_tools(prefixed) == selection.select_tools(text)
    assert selection.resolve_nav_target(prefixed, []) == selection.resolve_nav_target(text, [])
