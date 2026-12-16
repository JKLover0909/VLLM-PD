"""017 stream B: mọi route trong routes.txt có target; trang con cần mã máy; resolver có thứ tự."""
import json
import urllib.parse
from pathlib import Path

import pytest

from conftest import _tables
from fakes import FakeClient, FakeLLM
from domain.msm import config
from domain.msm.service import AgentService
from domain.msm.tools.read import MACHINE_PAGE_ROUTES, PAGE_ROUTES, navigate_page
from domain.msm.tools.selection import resolve_nav_target

ROOT = Path(__file__).resolve().parents[3]
ROUTES = [ln.split("\t")[0] for ln in
          (ROOT / "knowledge" / "msm" / "routes.txt").read_text(encoding="utf-8").splitlines()
          if ln.strip() and not ln.startswith("#")]

MACHINE_PAGES = {
    "machine_detail": "/app/msm-machine/msm-machine-list/msm-machine-detail",
    "machine_calibration": "/app/msm-machine/msm-machine-list/msm-machine-calibration",
    "machine_history": "/app/msm-machine/msm-machine-list/msm-machine-history",
    "msa_machine_detail": "/app/msm-machine/msa-machine-list/msa-machine-detail",
    "msa_plan_detail": "/app/msm-machine/msa-plan/msa-plan-detail",
}

PAIRS = [
    ("danh sách msa", None, ("msa_machine_list", None)),
    ("danh sách máy", None, ("machine_list", None)),
    ("danh sách", None, ("machine_list", None)),
    ("lưu trữ msa", None, ("msa_machine_archive", None)),
    ("lưu trữ", None, ("machine_archive", None)),
    ("kế hoạch msa", None, ("msa_plan", None)),
    ("kế hoạch hiệu chuẩn", None, ("plan", None)),
    ("mở danh sách kế hoạch hiệu chuẩn", None, ("plan", None)),
    ("trang chủ", None, ("home", None)),
    ("quản lý người dùng", None, ("system_management", None)),
    ("mở danh sách người dùng", None, ("system_management", None)),
    ("sơ đồ dẫn chuẩn", None, ("calib_trace_diagram", None)),
    ("lịch sử máy May11", ["May11"], ("machine_history", "May11")),
    ("hiệu chuẩn máy May11", ["May11"], ("machine_calibration", "May11")),
    ("chi tiết máy msa HA-06-01", ["HA-06-01"], ("msa_machine_detail", "HA-06-01")),
    ("mở máy May11", ["May11"], ("machine_detail", "May11")),
    ("mở kế hoạch của May11", ["May11"], ("machine_detail", "May11")),
]

def test_every_route_in_routes_txt_has_target():
    urls = {u for u, _ in PAGE_ROUTES.values()} | {u for u, _ in MACHINE_PAGE_ROUTES.values()}
    for r in ROUTES:
        if r == "/login":
            continue
        assert r in urls, r

def test_home_route_present():
    assert PAGE_ROUTES["home"][0] == "/app/home-page/"

@pytest.mark.parametrize("target,path", MACHINE_PAGES.items())
def test_machine_page_with_machine_id(target, path):
    res = navigate_page(None, target, machine_id="May11")
    assert res["nav"]["target"] == target
    assert res["nav"]["url"].startswith(path + "?route-data=")
    parsed = json.loads(urllib.parse.unquote(res["nav"]["url"].split("route-data=")[1]))
    assert parsed["machineData"]["machineId"] == "May11"

@pytest.mark.parametrize("target", sorted(MACHINE_PAGES))
def test_machine_page_without_machine_asks_for_machine(target):
    res = navigate_page(None, target)
    assert res["error"] == "CLARIFY_REQUIRED"
    assert "nav" not in res and "clarify" not in res

def test_unknown_target_asks_instead_of_falling_back():
    res = navigate_page(None, "unknown_screen_xyz")
    assert res["error"] == "CLARIFY_REQUIRED"
    assert "nav" not in res and "clarify" not in res
    assert "các màn hình" in res["message"]

@pytest.mark.parametrize("text,linked,want", PAIRS)
def test_resolve_nav_target(text, linked, want):
    assert resolve_nav_target(text, linked) == want

def _answer(content):
    return {"content": content, "tool_calls": []}

def _tool(cid, name, **args):
    return {"content": "", "tool_calls": [{"id": cid, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]}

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

def test_page_prefix_without_machine_still_routes_by_phrase(tmp_path):
    made = []
    svc = _service(tmp_path, [_answer(""), _answer("Đang mở màn hình kế hoạch MSA…")], made)
    out = svc.ask(FakeClient(_tables(), username="admin"), "admin:nav", "mở kế hoạch msa",
                  page="msm-machine-list")
    assert out["nav"]["target"] == "msa_plan"
    assert made[0].calls[0]["messages"][-1]["content"].startswith(
        "[Màn hình hiện tại: msm-machine-list]\n")

def test_clarify_turn_has_error_and_no_nav(tmp_path):
    svc = _service(tmp_path, [_tool("n1", "navigate_page", target="machine_history"),
                              _answer("Bạn cho tôi mã máy cần mở nhé.")])
    out = svc.ask(FakeClient(_tables(), username="admin"), "admin:clar", "mở lịch sử máy")
    rec = out["tool_calls"][0]
    assert rec["error"] == "CLARIFY_REQUIRED"
    assert "nav" not in rec
    assert out["nav"] is None
    assert "mã máy" in out["answer"]


@pytest.mark.parametrize("text", ["mở homework", "vào airplane mode", "mở planning board", "mở traceability"])
def test_resolver_ascii_keywords_match_whole_words(text):
    from domain.msm.tools.selection import resolve_nav_target
    assert resolve_nav_target(text, []) is None


@pytest.mark.parametrize("text,target", [("mở home", "home"), ("vào plan", "plan"), ("mở trace", "calib_trace_diagram"),
                                         ("mở msa plan", "msa_plan"), ("đi tới homepage", None)])
def test_resolver_ascii_keywords_whole_word_positive(text, target):
    from domain.msm.tools.selection import resolve_nav_target
    got = resolve_nav_target(text, [])
    assert (got[0] if got else None) == target

def test_open_machine_does_not_hijack_named_route(tmp_path):
    svc = _service(tmp_path, [_answer(""), _answer("Đang mở trang chủ…")])
    out = svc.ask(FakeClient(_tables(), username="admin"), "admin:hijack", "mở trang chủ",
                  page="msm-machine-detail", machine_id="AGENT-T01")
    assert out["nav"]["target"] == "home"

def test_open_machine_does_not_hijack_machine_list(tmp_path):
    svc = _service(tmp_path, [_answer(""), _answer("Đang mở danh sách máy…")])
    out = svc.ask(FakeClient(_tables(), username="admin"), "admin:hijack2", "mở danh sách máy",
                  page="msm-machine-detail", machine_id="AGENT-T01")
    assert out["nav"]["target"] == "machine_list"
