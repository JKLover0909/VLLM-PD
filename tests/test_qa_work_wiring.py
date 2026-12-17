"""Task 3: Abnormal QA tools -> Work wiring, scope label, per-user refusal.

Pins the plan's Review Focus #5: the system-wide scope label that
``qa_toolkit.map_result`` attaches (``details['scope']``) must flow through
``work_agent._stream``'s summary spread into the ``work_tools`` SSE event,
so users never read system-wide numbers as personal data.

Per the task ruling, the wiring helper lives in ``src/api/qa_toolkit.py``
(not ``src/api/main.py``, which cannot be imported in the minimal test
environment), so these tests call the helper directly — with the real work
module under an isolated registry fixture (template:
``tests/test_work_mms.py``) or with a duck-typed fake.
"""

import asyncio
import json
from types import SimpleNamespace as NS

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api import config, qa_toolkit, work_agent
from src.api.work_agent import Context, TOOL_BY_NAME
from src.auth.employee_directory import GUEST_EMPLOYEE_ID

ENV_KEYS = ("QA_ABNORMAL_API_URL", "QA_ABNORMAL_USER", "QA_ABNORMAL_PASS")
FAKE_ENV = {
    "QA_ABNORMAL_API_URL": "http://mes-api.invalid",
    "QA_ABNORMAL_USER": "svc-reader",
    "QA_ABNORMAL_PASS": "synthetic-pass",
}
ABN_TOOL_NAMES = frozenset(tool.name for tool in qa_toolkit.ABNORMAL_TOOLS)
ABN_BACKEND_NAMES = frozenset(
    name for name in ABN_TOOL_NAMES if name.startswith("abn_")
) | {"abn_open_in_source"}


def _set_env(monkeypatch):
    for name, value in FAKE_ENV.items():
        monkeypatch.setenv(name, value)


def _del_env(monkeypatch):
    for name in ENV_KEYS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def registry():
    """Isolate work_agent global state (template: tests/test_work_mms.py)."""
    original_tools = work_agent.TOOLS
    original_tool_map = dict(work_agent.TOOL_BY_NAME)
    original_mms_names = set(work_agent.MMS_TOOL_NAMES)
    original_backends = dict(work_agent._backends)
    yield
    work_agent.TOOLS = original_tools
    work_agent.TOOL_BY_NAME.clear()
    work_agent.TOOL_BY_NAME.update(original_tool_map)
    work_agent.MMS_TOOL_NAMES.clear()
    work_agent.MMS_TOOL_NAMES.update(original_mms_names)
    work_agent._backends.clear()
    work_agent._backends.update(original_backends)


def test_abnormal_tools_registered_when_enabled(registry, monkeypatch):
    _set_env(monkeypatch)
    qa_toolkit.register_abnormal_tools(work_agent, enabled=True)
    assert ABN_TOOL_NAMES <= set(TOOL_BY_NAME)
    assert "abn_search_reports" in TOOL_BY_NAME
    assert all(
        TOOL_BY_NAME[name].guest_allowed is False for name in ABN_TOOL_NAMES
    )
    # A guest is denied before any backend could run.
    call = NS(function=NS(name="abn_search_reports", arguments="{}"))
    guest = Context(NS(id=GUEST_EMPLOYEE_ID), "vi")
    result = asyncio.run(work_agent._execute(call, guest, "general_affairs"))
    assert result.status == "DENIED"


def test_backends_registered(registry, monkeypatch):
    _set_env(monkeypatch)
    qa_backends = qa_toolkit.register_abnormal_tools(work_agent, enabled=True)
    assert set(qa_backends) == ABN_BACKEND_NAMES
    # Simulate main.py: configure replaces the whole map, so QA backends
    # must survive the merge with the pre-existing ones.
    async def base_backend(args, ctx):
        return work_agent.ToolResult("base")

    work_agent.configure(
        verify_employee=lambda eid: NS(id=eid),
        rate_limiter=lambda *a, **k: None,
        backends={"hr_directory": base_backend, **qa_backends},
    )
    assert ABN_BACKEND_NAMES <= set(work_agent._backends)
    assert "hr_directory" in work_agent._backends


def test_system_prompt_pins_scope_rules():
    assert "toàn hệ thống" in work_agent.SYSTEM
    assert "abn_open_in_source" in work_agent.SYSTEM


def test_wiring_skipped_when_flag_off(registry, monkeypatch):
    _set_env(monkeypatch)  # env complete: only the flag can gate
    qa_backends = qa_toolkit.register_abnormal_tools(work_agent, enabled=False)
    assert qa_backends == {}
    assert not any(name in TOOL_BY_NAME for name in ABN_TOOL_NAMES)
    assert not any(tool.name.startswith("abn_") for tool in work_agent.TOOLS)


def test_wiring_skipped_when_env_missing(registry, monkeypatch):
    _del_env(monkeypatch)  # flag on: only the missing env can gate
    qa_backends = qa_toolkit.register_abnormal_tools(work_agent, enabled=True)
    assert qa_backends == {}
    assert not any(name in TOOL_BY_NAME for name in ABN_TOOL_NAMES)


def test_helper_uses_injected_work_module(monkeypatch):
    _set_env(monkeypatch)
    registered = []
    fake_work = NS(register_tools=registered.append)
    qa_backends = qa_toolkit.register_abnormal_tools(fake_work, enabled=True)
    assert registered == [qa_toolkit.ABNORMAL_TOOLS]
    assert set(qa_backends) == ABN_BACKEND_NAMES


def test_config_flag_defaults_off():
    # _flag pattern with default "false"; QA tools only exist on the Work
    # surface, so WORK_AGENT_ENABLED gates this flag as well.
    assert hasattr(config, "QA_UNIFIED_TOOLS_ENABLED")
    assert config.QA_UNIFIED_TOOLS_ENABLED is False


def test_scope_label_flows_into_work_tools_summary(registry, monkeypatch):
    """Review Focus #5: the system-wide scope label must ride along in the
    work_tools summary the UI renders; otherwise users read system-wide
    QA numbers as personal data."""
    _set_env(monkeypatch)
    qa_backends = qa_toolkit.register_abnormal_tools(work_agent, enabled=True)

    async def search(args, ctx):
        # Exactly what the real backend returns for a successful query.
        return qa_toolkit.map_result(
            qa_toolkit.ABNORMAL_SPEC,
            {"total": 1, "rows": [{"Form_Id": "Q0202-07-20261201-0001"}]},
        )

    async def no_limit(*_args, **_kwargs):
        return None

    work_agent.configure(
        verify_employee=lambda eid: NS(id=eid, name="employee", department="ICT"),
        rate_limiter=no_limit,
        # The fake backend comes last: it must win over the real (network)
        # backend for abn_search_reports while the rest stay merged.
        backends={**qa_backends, "abn_search_reports": search},
    )

    first_call = NS(
        id="abn-1",
        function=NS(name="abn_search_reports", arguments="{}"),
    )
    responses = iter([
        NS(choices=[NS(message=NS(content="", tool_calls=[first_call]))]),
        NS(choices=[NS(message=NS(
            content="Có 1 báo cáo bất thường; số liệu toàn hệ thống.",
            tool_calls=None,
        ))]),
    ])
    client = NS(calls=[], chat=NS(completions=NS(create=None)))

    async def create(**kwargs):
        client.calls.append(kwargs)
        return next(responses)

    client.chat.completions.create = create
    monkeypatch.setattr(work_agent, "_client_factory", lambda: client)

    app = FastAPI()
    app.include_router(work_agent.router)
    response = TestClient(app).post(
        "/work/stream",
        json={
            "question": "Có những báo cáo bất thường nào gần đây?",
            "employee_id": "123456",
        },
    )
    assert response.status_code == 200, response.text
    # The wired tool is offered to the model.
    offered = {tool["function"]["name"] for tool in client.calls[0]["tools"]}
    assert "abn_search_reports" in offered
    events = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    assert events[-1]["type"] == "done"
    summary = next(event for event in events if event["type"] == "work_tools")
    item = next(
        entry for entry in summary["items"]
        if entry["name"] == "abn_search_reports"
    )
    # Review Focus #5: the scope label is part of the visible summary.
    assert item["scope"] == "system"
    assert item["scope_note"] == qa_toolkit.ABNORMAL_SPEC.scope_note
    assert "toàn hệ thống" in item["scope_note"]
