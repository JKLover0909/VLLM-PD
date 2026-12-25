"""SPC tools wired into Work through ``qa_toolkit``. All data here is invented."""
from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace as NS

import pytest

from src.api import qa_toolkit, work_agent
from src.integrations.spc.client import SpcClient
from src.integrations.spc.tools import TOOLS
from tests.test_spc_tools import Fake

URL = "http://spc.invalid"
NAMES = {f"spc_{name}" for name in TOOLS}


class FakeWork:
    def __init__(self):
        self.tools = []

    def register_tools(self, tools):
        self.tools.extend(tools)


def _ctx():
    return work_agent.Context(NS(id="000000"), "vi")


def _backends(monkeypatch, fake):
    monkeypatch.setenv("QA_SPC_API_URL", URL)
    return qa_toolkit.build_backends(dataclasses.replace(
        qa_toolkit.SPC_SPEC, client_factory=lambda env, tool_name: fake))


@pytest.mark.parametrize("env", [{}, {"QA_SPC_API_URL": "   "}])
def test_not_registered_without_url(env):
    work = FakeWork()
    assert qa_toolkit.register_qa_tools(
        work, enabled=True, env=env, specs=(qa_toolkit.SPC_SPEC,)) == {}
    assert work.tools == []


def test_registered_tools_are_prefixed_and_strict():
    work = FakeWork()
    backends = qa_toolkit.register_qa_tools(
        work, enabled=True, env={"QA_SPC_API_URL": URL}, specs=(qa_toolkit.SPC_SPEC,))
    assert set(backends) == NAMES == {t.name for t in work.tools}
    assert all(t.argument_schema["additionalProperties"] is False for t in work.tools)
    assert all(t.guest_allowed is False for t in work.tools)
    assert qa_toolkit.SPC_SPEC in qa_toolkit.QA_SPECS


def test_factory_rejects_blank_url():
    with pytest.raises(ValueError) as excinfo:
        qa_toolkit._spc_client_factory({"QA_SPC_API_URL": "  "}, "find_line")
    assert str(excinfo.value) == "QA_SPC_API_URL must be set and non-blank"


def test_factory_builds_one_read_only_client(monkeypatch):
    monkeypatch.setattr(qa_toolkit, "_CLIENT_CACHE", {})
    env = {"QA_SPC_API_URL": f"  {URL}/  "}
    client = qa_toolkit._spc_client_factory(env, "find_line")
    assert isinstance(client, SpcClient) and client.api_url == URL
    assert type(client.session).__name__ == "ReadOnlySession"
    assert qa_toolkit._spc_client_factory(env, "get_trend") is client


@pytest.mark.asyncio
async def test_empty_month_of_measurements_is_not_found(monkeypatch):
    backends = _backends(monkeypatch, Fake(rows=[]))
    result = await backends["spc_get_measurements"](
        {"line": "025001", "month": "2026-12"}, _ctx())
    assert result.status == "NOT_FOUND"


@pytest.mark.asyncio
async def test_unknown_machine_lock_is_not_found(monkeypatch):
    backends = _backends(monkeypatch, Fake(lock=("",)))
    result = await backends["spc_check_lock"]({"machine_id": "M99"}, _ctx())
    assert result.status == "NOT_FOUND"


@pytest.mark.asyncio
async def test_client_error_is_unavailable_without_details(monkeypatch):
    backends = _backends(monkeypatch, Fake(error=True))
    result = await backends["spc_get_line_summary"]({"line": "025001"}, _ctx())
    assert result.status == "UNAVAILABLE"
    assert "request failed" not in result.text and URL not in result.text


@pytest.mark.asyncio
async def test_summary_without_rule_checks_is_verified(monkeypatch):
    backends = _backends(monkeypatch, Fake())
    result = await backends["spc_get_line_summary"]({"line": "025001"}, _ctx())
    assert result.status == "VERIFIED"
    assert "rule_checks" not in json.loads(result.text)
    assert result.sources[0]["source_scope"] == "spc"
    assert result.details["scope"] == "system"


@pytest.mark.asyncio
@pytest.mark.parametrize("name,arguments", [
    ("spc_get_line_summary", {}),
    ("spc_get_line_summary", {"line": "025001", "month": "2026-12"}),
    ("spc_get_trend", {"line": "025001", "client": "x"}),
    ("spc_check_lock", {"department": "A"}),
    ("spc_get_measurements", {"line": 25001}),
    ("spc_get_measurements", {"line": "abc"}),
])
async def test_bad_model_arguments_end_as_error_result(monkeypatch, name, arguments):
    """Through the real Work executor: the tool fns would raise ``TypeError``."""
    fake = Fake()
    backends = _backends(monkeypatch, fake)
    monkeypatch.setattr(work_agent, "_backends", backends)
    monkeypatch.setattr(work_agent, "TOOL_BY_NAME",
                        {t.name: t for t in qa_toolkit.SPC_TOOLS})
    call = NS(function=NS(name=name, arguments=json.dumps(arguments)))
    ctx = work_agent.Context(NS(id="not-guest"), "vi")  # guests are denied first
    result = await work_agent._execute(call, ctx, "")
    assert result.status == "ERROR"
    assert fake.calls == []


@pytest.mark.parametrize("phrase", [
    "`spc_*`",
    "Số đo phải nêu tháng của dữ liệu",
    "không tách theo tháng",
    "`spc_find_line`",
    "ngưỡng Cpk",
    "không có nghĩa là không có vấn đề",
    "biểu đồ P",
    "danh sách lỗi",
    "web SPC có thể có giá trị",
    "Xu hướng phải nêu khoảng ngày",
])
def test_system_prompt_states_spc_rules(phrase):
    assert phrase in " ".join(work_agent.SYSTEM.split())


@pytest.mark.asyncio
@pytest.mark.parametrize("name,arguments,fake,expected", [
    ("spc_check_lock", {"machine_id": "M99"}, Fake(lock=("",)),
     "Không tìm thấy máy M99 trên SPC. Không được hiểu là máy không bị khoá."),
    ("spc_find_line", {"keyword": "zzz"}, Fake(),
     "Chỉ tìm trong các line có liên kết checksheet; line không liên kết không được tìm."),
    ("spc_get_measurements", {"line": "025001", "month": "2026-01"}, Fake(rows=[]),
     "Line 025001, tháng 2026-01: không có số đo."),
    ("spc_get_measurements", {"line": "025001", "month": "2026-12", "lot": "LOT-Z"}, Fake(),
     "Line 025001, tháng 2026-12, LOT LOT-Z: không có số đo."),
])
async def test_not_found_keeps_its_context(monkeypatch, name, arguments, fake, expected):
    result = await _backends(monkeypatch, fake)[name](arguments, _ctx())
    assert result.status == "NOT_FOUND"
    assert result.text == f"Không tìm thấy dữ liệu trong SPC · MKHC. {expected}"


def test_other_domains_keep_the_fixed_not_found_text():
    result = qa_toolkit.map_result(
        qa_toolkit.ABNORMAL_SPEC, {"total": 0, "not_found": "SECRET"})
    assert result.status == "NOT_FOUND"
    assert result.text == f"Không tìm thấy dữ liệu trong {qa_toolkit.ABNORMAL_SPEC.title}."


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["spc_get_line_summary", "spc_get_measurements", "spc_get_trend"])
@pytest.mark.parametrize("type_rsmr,expected", [
    ("", "Không xác định được loại biểu đồ của line: hãy kiểm tra lại mã line, "
         "hoặc đây có thể là line biểu đồ P (chưa hỗ trợ)."),
    ("P", "Chưa hỗ trợ loại biểu đồ của line này."),
])
async def test_unknown_or_unsupported_line_is_not_verified(
        monkeypatch, name, type_rsmr, expected):
    """SPC answers an unknown line with a blank record, so it must not look like data."""
    result = await _backends(monkeypatch, Fake(type_rsmr=type_rsmr))[name](
        {"line": "999999"}, _ctx())
    assert result.status == "NOT_FOUND"
    assert result.text == f"Line 999999: {expected}"
    assert result.sources == []


def test_other_domains_ignore_the_supported_flag():
    result = qa_toolkit.map_result(
        qa_toolkit.ABNORMAL_SPEC, {"supported": False, "line": "SECRET", "message": "x"})
    assert result.status == "VERIFIED"
