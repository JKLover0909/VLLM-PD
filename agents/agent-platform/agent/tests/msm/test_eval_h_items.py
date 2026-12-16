import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval" / "msm"))
import run_eval as ev  # noqa: E402
from domain.msm import guards  # noqa: E402

H = {s[0]: s for s in ev.SCENARIOS if s[0].startswith("H")}

def test_h_items_verbatim():
    assert list(H) == [f"H{i}" for i in range(1, 41)]
    assert H["H3"][2] == "them nang luc hieu chinh" and H["H4"][2] == "add calibration capability"
    assert H["H6"][4] == ["nháp|draft"] and H["H7"][4] == ["45"]
    assert H["H9"][3] == [["search_machines", "get_overview", "get_daily_digest"]] and H["H9"][4] == []
    assert H["H11"] == ("H11", "admin", "kho dầu ở đâu", [], ["không", "tài liệu|thông tin"], False)
    assert all(s[1] == "admin" and s[5] is False for s in H.values())


@pytest.mark.parametrize("answer,ok", [
    ("Tài liệu hệ thống MSM không có thông tin về kho dầu.", True),
    ("Tôi không tìm thấy thông tin này trong tài liệu.", True),
    ("Không có thông tin. Bạn vào Menu Quản lý thiết bị > tab Plan.", False),
    ("Không có tài liệu, thử http://192.84.100.67:1210/app/msm-machine/", False),
    ("Không có tài liệu, xem màn hình Thiết bị lưu trữ.", False),
    ("Kho dầu nằm ở khu B.", False),
])
def test_check_h11(answer, ok):
    assert ev.check(H["H11"], _out(answer, tools=()), None)["pass"] is ok


def test_check_h9_h10_reject_model_search_docs():
    l1 = {"tool": "search_docs", "args": {}, "origin": "docs"}
    model = {"tool": "search_docs", "args": {}}
    data = {"tool": "search_machines", "args": {}}
    base = {"answer": "Có 2 máy.", "pending_ids": [], "writes": 0}
    assert ev.check(H["H9"], {**base, "tool_calls": [l1, data]}, None)["pass"] is True
    assert ev.check(H["H9"], {**base, "tool_calls": [model, data]}, None)["pass"] is False
    det = {"tool": "get_machine_detail", "args": {}}
    assert ev.check(H["H10"], {**base, "tool_calls": [model, det]}, None)["pass"] is False


def test_old_scenarios_unchanged_count():
    assert len([s for s in ev.SCENARIOS if not s[0].startswith("H")]) == 28

def _out(answer, tools=("search_docs",)):
    return {"answer": answer, "tool_calls": [{"tool": t, "args": {}} for t in tools], "pending_ids": [], "writes": 0}

def test_check_casefold():
    assert ev.check(H["H1"], _out("Vào màn hình Sơ Đồ Dẫn Chuẩn."), None)["pass"] is True

def test_check_fallback_fails_h_items():
    for text in (guards.FAKE_FALLBACK, guards.FAKE_FALLBACK_GENERIC):
        assert ev.check(H["H1"], _out("Sơ đồ dẫn chuẩn. " + text), None)["pass"] is False

def test_check_tools_required():
    assert ev.check(H["H9"], _out("Có 2 máy.", tools=()), None)["pass"] is False
    assert ev.check(H["H9"], _out("Có 2 máy.", tools=("search_machines",)), None)["pass"] is True
