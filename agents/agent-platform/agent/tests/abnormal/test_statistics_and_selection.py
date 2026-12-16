"""get_statistics tool, tool selection and prompt line (design D6-D7, task A2)."""
import datetime as dt
import json
import re
from zoneinfo import ZoneInfo

import pytest
import requests

import domain.abnormal.tools.statistics as statistics
from domain.abnormal.prompts import SYSTEM_PROMPT
from domain.abnormal.readonly import readonly_abnormal_client
from domain.abnormal.tools import TOOLS, get_llm_tools_schema
from domain.abnormal.tools.selection import select_tools

TZ = ZoneInfo("Asia/Ho_Chi_Minh")
FIXED_NOW = dt.datetime(2026, 11, 28, 10, 30, 0, tzinfo=TZ)


@pytest.fixture(autouse=True)
def fixed_now(monkeypatch):
    monkeypatch.setattr(statistics.rules, "now", lambda: FIXED_NOW)


def _client_with_rows(rows):
    client = readonly_abnormal_client("svc", "pw")
    client.token = "t"
    client.token_only = True
    sent = []

    def transport(request, **kw):
        sent.append((request.url, json.loads(request.body)))
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps({"code": 200, "data": rows}).encode()
        response.headers["content-type"] = "application/json"
        return response

    client.s._transport = transport
    return client, sent


def test_statistics_product_all():
    rows = [{"Product_Id": "3736-0070", "S": 1, "S_1": 2, "A": 3,
             "B_1": 4, "B_2": 5, "Unset": 0, "Total": 15}]
    client, sent = _client_with_rows(rows)
    out = statistics.get_statistics(client, "product", "all")
    assert out["scope"] == "product"
    assert out["window"] == "all"
    assert out["rows"] == rows
    assert out["total"] == 15
    assert out["source"] == "AB_PRODUCT_00_GETSTAT_2"
    assert sent[0][1]["ActionName"] == "AB_PRODUCT_00_GETSTAT_2"
    assert sent[0][1]["Condition"] == {"Type": "Product_Id", "Time": ""}


def test_statistics_machine_window_uses_integer_bounds():
    client, sent = _client_with_rows([{"Machine_Id": "D202-01", "C_1": 1, "C_2": 0,
                                       "Unset": 0, "Total": 1}])
    out = statistics.get_statistics(client, "machine", "1w")
    assert out["total"] == 1
    assert sent[0][1]["ActionName"] == "AB_P_00_GETSTAT_07"
    cond = sent[0][1]["Condition"]
    assert cond["Type"] == "Machine_Id"
    match = re.fullmatch(r" where Found_Date <= (\d+) && Found_Date >= (\d+) ", cond["Time"])
    assert match is not None
    assert int(match.group(1)) - int(match.group(2)) == 7 * 86400


def test_statistics_windows_map_to_days():
    for window, days in (("1y", 365), ("1m", 30), ("1w", 7)):
        client, sent = _client_with_rows([])
        statistics.get_statistics(client, "product", window)
        times = sent[0][1]["Condition"]["Time"]
        to_s, from_s = (int(x) for x in re.findall(r"\d+", times))
        assert to_s - from_s == days * 86400


@pytest.mark.parametrize("scope,window", [
    ("hole", "all"), ("product", "2w"), (None, "all"), ("machine", None),
])
def test_statistics_invalid_args_send_nothing(scope, window):
    client, sent = _client_with_rows([])
    out = statistics.get_statistics(client, scope, window)
    assert out["error"] == "BAD_ARGS"
    assert sent == []


def test_selection_includes_statistics_for_statistics_query():
    assert "get_statistics" in select_tools("thống kê báo cáo bất thường theo sản phẩm")
    assert "get_statistics" in select_tools("máy nào nhiều lỗi nhất")


def test_statistics_registered_tool_schema_size_cap():
    assert "get_statistics" in TOOLS
    payload = json.dumps(get_llm_tools_schema(), ensure_ascii=False)
    assert len(payload) < 12000


def test_prompt_has_single_appended_statistics_line():
    assert "get_statistics" in SYSTEM_PROMPT
    assert "Không tự tính ngày" in SYSTEM_PROMPT
    assert SYSTEM_PROMPT.count("get_statistics") == 1
