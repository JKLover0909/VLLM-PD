import json
import urllib.parse
from unittest.mock import MagicMock
import pytest

from domain.msm.tools.read import navigate_page, PAGE_ROUTES
from domain.msm.tools.registry import ORDER
from domain.msm.tools.selection import select_tools


def test_navigate_page_canonical_targets():
    tb = MagicMock()
    targets = ["machine_list", "calib_trace_diagram", "msa_plan", "machine_archive", "msa_machine_list"]
    for t in targets:
        res = navigate_page(tb, t)
        assert "nav" in res
        assert res["nav"]["target"] == t
        assert res["nav"]["url"] == PAGE_ROUTES[t][0]
        assert res["nav"]["title"] == PAGE_ROUTES[t][1]
        assert "Đang chuyển đến màn hình" in res["message"]


def test_navigate_page_machine_detail():
    tb = MagicMock()
    res = navigate_page(tb, "machine_detail", machine_id="May11")
    assert "nav" in res
    assert res["nav"]["target"] == "machine_detail"
    assert "/app/msm-machine/msm-machine-list/msm-machine-detail" in res["nav"]["url"]
    assert "route-data=" in res["nav"]["url"]
    # Decode route data and verify payload structure
    qs = res["nav"]["url"].split("route-data=")[1]
    parsed = json.loads(urllib.parse.unquote(qs))
    assert parsed["machineData"]["machineId"] == "May11"
    assert "Chi tiết máy May11" in res["nav"]["title"]


def test_navigate_page_unknown_asks_for_target():
    tb = MagicMock()
    res = navigate_page(tb, "unknown_screen_xyz")
    assert res["error"] == "CLARIFY_REQUIRED"
    assert "nav" not in res


def test_navigate_page_in_registry():
    assert "navigate_page" in ORDER


def test_select_tools_navigation_intent():
    queries = [
        "Mở sơ đồ dẫn chuẩn",
        "Vào danh sách máy",
        "Chuyển đến màn hình kế hoạch MSA",
        "Xem màn hình lưu trữ thiết bị",
        "Đi tới sơ đồ hiệu chuẩn",
    ]
    for q in queries:
        selected = select_tools(q)
        assert "navigate_page" in selected, f"navigate_page not selected for query: '{q}'"


def test_server_chat_returns_nav(monkeypatch):
    import sys
    from pathlib import Path
    apps_dir = str(Path(__file__).resolve().parents[2] / "apps" / "msm")
    if apps_dir not in sys.path:
        sys.path.insert(0, apps_dir)
    import server
    from unittest.mock import MagicMock

    mock_svc = MagicMock()
    mock_svc.ask.return_value = {
        "answer": "Đang chuyển đến màn hình Sơ đồ dẫn chuẩn…",
        "pending": [],
        "tool_calls": [],
        "forms": [],
        "nav": {
            "url": "/app/msm-machine/msm-calib-trace-diagram",
            "title": "Sơ đồ dẫn chuẩn",
            "target": "calib_trace_diagram",
        },
    }
    monkeypatch.setattr(server.deps, "SVC", mock_svc)
    mock_client = MagicMock()
    mock_client.username = "admin"

    body = server.ChatIn(message="Mở sơ đồ dẫn chuẩn")
    res = server.chat(body, auth=("key1", mock_client))   # auth = (cache key, client) từ dependency
    assert "nav" in res
    assert res["nav"]["target"] == "calib_trace_diagram"
    assert res["nav"]["url"] == "/app/msm-machine/msm-calib-trace-diagram"
    assert res["nav"]["title"] == "Sơ đồ dẫn chuẩn"

