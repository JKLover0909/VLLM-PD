import asyncio
import json
from types import SimpleNamespace as NS

import pytest

from src.api import work_agent, work_mms
from src.api.work_agent import Context, TOOL_BY_NAME


@pytest.fixture
def registry(monkeypatch):
    original_functions = {
        name: spec["fn"] for name, spec in work_mms._MMS_TOOLS.items()
    }
    original_tools = work_agent.TOOLS
    original_tool_map = dict(
        work_agent.TOOL_BY_NAME
    )
    original_mms_names = set(work_agent.MMS_TOOL_NAMES)
    original_backends = dict(work_agent._backends)
    work_agent.register_tools(work_mms.MMS_TOOLS)
    yield
    for name, function in original_functions.items():
        work_mms._MMS_TOOLS[name]["fn"] = function
    work_agent.TOOLS = original_tools
    work_agent.TOOL_BY_NAME.clear()
    work_agent.TOOL_BY_NAME.update(original_tool_map)
    work_agent.MMS_TOOL_NAMES.clear()
    work_agent.MMS_TOOL_NAMES.update(original_mms_names)
    work_agent._backends.clear()
    work_agent._backends.update(original_backends)


def test_mms_catalog_contains_only_read_tools_and_strict_schemas(registry):
    names = {tool.name for tool in work_mms.MMS_TOOLS}
    assert len(names) == 11
    assert all(name.startswith("mms_") for name in names)
    work_agent.register_tools(work_mms.MMS_TOOLS)
    assert all(TOOL_BY_NAME[name].guest_allowed for name in names)
    parameters = TOOL_BY_NAME["mms_get_downtime"].schema()["function"]["parameters"]
    assert parameters["required"] == ["machine_id", "from_date", "to_date"]
    assert parameters["additionalProperties"] is False
    assert "additionalProperties" not in parameters["properties"]
    assert not any("write" in name or "delete" in name for name in names)


def test_guest_can_invoke_mms_tool(registry, monkeypatch):
    from src.api.work_agent import _execute

    called = []

    async def backend(args, ctx):
        called.append(args)
        return work_mms.ToolResult("ok")

    monkeypatch.setitem(work_agent._backends, "mms_search_machines", backend)
    call = NS(function=NS(
        name="mms_search_machines", arguments='{"query":"x"}'
    ))
    context = Context(NS(id="000000"), "vi")
    result = asyncio.run(_execute(call, context, "general_affairs"))
    assert result.text == "ok"
    assert called == [{"query": "x"}]


def test_views_client_uses_allowlist_api_key_and_data_anchor(
    registry, monkeypatch
):
    seen = []

    class FakeResponse:
        status_code = 200

        def __init__(self, url):
            self.url = url

        def json(self):
            if self.url.endswith("/data-as-of"):
                return {
                    "as_of_date": "2026-12-10",
                    "data_max_at": "2026-12-10T10:00:00",
                    "extracted_at": "2026-12-10T10:05:00",
                }
            return {
                "items": [{"machine_id": "SYNTH-01"}],
                "total": 1,
                "page": 1,
                "page_size": 100,
                "as_of_date": "2026-12-10",
            }

    class FakeSession:
        def __init__(self):
            self.headers = {}

        def get(self, url, **kwargs):
            seen.append((url, kwargs, dict(self.headers)))
            return FakeResponse(url)

    monkeypatch.setenv("MMS_VIEW_API_URL", "http://views.invalid")
    monkeypatch.setenv("MMS_VIEW_API_KEY", "synthetic-key")
    client = work_mms.MmsViewClient(
        base_url="http://views.invalid",
        api_key="synthetic-key",
        session=FakeSession(),
    )
    monkeypatch.setattr(work_mms, "_client", lambda: client)
    result = work_mms._run("search_machines", {"query": "synthetic"})
    assert "SYNTH-01" in result.text
    assert result.sources[0]["data_as_of"] == "2026-12-10T10:00:00"
    machine_call = next(c for c in seen if c[0].endswith("/machines"))
    assert machine_call[1]["params"]["query"] == "synthetic"
    assert machine_call[2]["X-API-Key"] == "synthetic-key"


def test_unavailable_mms_results_are_marked_and_warn_against_zero_fabrication(
    registry, monkeypatch
):
    monkeypatch.setenv("MMS_VIEW_API_URL", "http://views.invalid")
    monkeypatch.setenv("MMS_VIEW_API_KEY", "synthetic-key")
    monkeypatch.setattr(work_mms, "_client", lambda: NS())
    work_mms._MMS_TOOLS["get_downtime"]["fn"] = (
        lambda _client, **_kw: {
            "found": False,
            "total": 0,
            "rows": [],
            "note": "unavailable",
            "unavailable": True,
            "data_as_of": None,
        }
    )
    result = work_mms._run(
        "get_downtime",
        {
            "machine_id": "SYNTH-01",
            "from_date": "2026-12-01",
            "to_date": "2026-12-02",
        },
    )
    assert result.unverified
    assert result.details["unavailable"]
    assert "Không suy đoán" in result.text


def test_work_backend_dispatches_to_mms_tool(monkeypatch):
    monkeypatch.setenv("MMS_VIEW_API_URL", "http://views.invalid")
    monkeypatch.setenv("MMS_VIEW_API_KEY", "synthetic-key")
    calls = []

    def fake_run(name, args):
        calls.append((name, args))
        return work_mms.ToolResult("ok")

    monkeypatch.setattr(work_mms, "_run", fake_run)
    backend = work_mms.build_backends()["mms_search_machines"]
    context = Context(NS(id="employee"), "vi")
    result = asyncio.run(backend({"query": "SYNTH"}, context))
    assert result.text == "ok"
    assert calls == [
        ("search_machines", {"query": "SYNTH"}),
    ]


def test_missing_views_url_or_key_fails_closed(monkeypatch):
    monkeypatch.setenv("MMS_VIEW_API_URL", "http://views.invalid")
    monkeypatch.delenv("MMS_VIEW_API_KEY", raising=False)
    assert not work_mms.configured()
    result = work_mms._run("search_machines", {"query": "SYNTH"})
    assert "chưa được cấu hình" in result.text


@pytest.mark.parametrize("identity", ["123456", "000000"])
def test_work_stream_calls_mms_tool_and_returns_views_provenance(registry, monkeypatch, identity):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.api import chat_stream, work_agent as agent

    async def no_limit(*_args, **_kwargs):
        return None

    class ReplyClient:
        def __init__(self):
            self.calls = []
            self.chat = NS(completions=NS(create=self.create))

        async def create(self, **kwargs):
            self.calls.append(kwargs)
            if len(self.calls) == 1:
                call = NS(
                    id="mms-call",
                    function=NS(
                        name="mms_search_machines",
                        arguments='{"query":"SYNTH-01"}',
                    ),
                )
                message = NS(content="", tool_calls=[call])
            else:
                message = NS(
                    content="Máy tổng hợp SYNTH-01 đang hoạt động; dữ liệu đến ngày test.",
                    tool_calls=None,
                )
            return NS(choices=[NS(message=message)])

    client = ReplyClient()
    monkeypatch.setattr(agent, "_client_factory", lambda: client)
    monkeypatch.setattr(chat_stream, "CHAT_WEB_SEARCH_ENABLED", False)
    monkeypatch.setattr(work_mms, "configured", lambda: True)
    monkeypatch.setenv("MMS_VIEW_API_URL", "http://views.invalid")
    monkeypatch.setenv("MMS_VIEW_API_KEY", "synthetic-key")

    seen = []

    class FakeResponse:
        status_code = 200

        def __init__(self, url):
            self.url = url

        def json(self):
            if self.url.endswith("/data-as-of"):
                return {
                    "as_of_date": "2026-12-10",
                    "data_max_at": "2026-12-10T10:00:00",
                    "extracted_at": "2026-12-10T10:05:00",
                }
            return {
                "items": [{"machine_id": "SYNTH-01", "status_name": "Running"}],
                "total": 1,
                "page": 1,
                "page_size": 100,
                "as_of_date": "2026-12-10",
            }

    class FakeSession:
        def __init__(self):
            self.headers = {"X-API-Key": "synthetic-key"}

        def get(self, url, **kwargs):
            seen.append(url)
            return FakeResponse(url)

    monkeypatch.setattr(
        work_mms, "_client",
        lambda: work_mms.MmsViewClient(
            base_url="http://views.invalid",
            api_key="synthetic-key",
            session=FakeSession(),
        ),
    )
    agent.configure(
        verify_employee=lambda eid: NS(id=eid, name="employee", department="ICT"),
        rate_limiter=no_limit,
        backends={**work_mms.build_backends()},
    )
    app = FastAPI()
    app.include_router(agent.router)
    response = TestClient(app).post(
        "/work/stream",
        json={
            "question": "Tình trạng máy SYNTH-01 thế nào?",
            "employee_id": identity,
        },
    )
    names = [t["function"]["name"] for t in client.calls[0]["tools"]]
    assert len(names) == len(set(names))
    assert "mms_search_machines" in names
    assert response.status_code == 200
    events = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    assert events[-1]["type"] == "done"
    summary = next(item for item in events if item["type"] == "work_tools")
    assert summary["items"][0]["name"] == "mms_search_machines"
    sources = next(item for item in events if item["type"] == "sources")
    assert sources["sources"][0]["data_as_of"] == "2026-12-10T10:00:00"
    assert "SYNTH-01" in "".join(
        item.get("content", "") for item in events if item["type"] == "token"
    )
    assert "http://views.invalid/api/v1/machines" in seen
    assert "http://views.invalid/api/v1/data-as-of" in seen
    offered = {
        tool["function"]["name"]
        for tool in client.calls[0]["tools"]
    }
    assert "mms_search_machines" in offered


@pytest.mark.parametrize('state,expected', [(None,'PARTIAL'), (0,'VERIFIED')])
def test_state_null_is_not_offline(registry, monkeypatch, state, expected):
    monkeypatch.setattr(work_mms, 'configured', lambda: True)
    monkeypatch.setattr(work_mms, '_client', lambda: NS())
    work_mms._MMS_TOOLS['get_machine_current_state']['fn'] = lambda *a, **kw: {
        'found': True, 'total': 1, 'data_as_of':'2026-12-11',
        'rows':[{'machine_id':'SYN-01','state_name':None,'state_code':state}]}
    assert work_mms._run('get_machine_current_state', {'machine_id':'SYN-01'}).status == expected


def test_range_is_clamped_to_data_anchor(monkeypatch):
    from datetime import date
    from types import SimpleNamespace as NS
    seen = {}
    monkeypatch.setenv("MMS_VIEW_API_URL", "http://mms.test")
    monkeypatch.setenv("MMS_VIEW_API_KEY", "k")
    monkeypatch.setattr(work_mms, "_client", lambda: NS(get_anchor=lambda: NS(as_of_date=date(2026, 12, 11)), s=NS(close=lambda: None)))
    def fn(_client, **kw):
        seen.update(kw)
        return {"rows": [], "total": 0, "found": True, "data_as_of": "2026-12-11"}
    monkeypatch.setitem(work_mms._MMS_TOOLS, "get_downtime", {"fn": fn})
    result = work_mms._run("get_downtime", {"machine_id": "M1", "from_date": "2026-12-01", "to_date": "2026-12-17"})
    assert seen["to_date"] == "2026-12-11" and "cắt từ 2026-12-17" in result.text
    seen.clear()
    late = work_mms._run("get_downtime", {"machine_id": "M1", "from_date": "2026-12-14", "to_date": "2026-12-17"})
    assert not seen and late.status == "PARTIAL" and "sau mốc dữ liệu" in late.text
    ok = work_mms._run("get_downtime", {"machine_id": "M1", "from_date": "2026-12-01", "to_date": "2026-12-10"})
    assert seen["to_date"] == "2026-12-10" and "note_range" not in ok.text
