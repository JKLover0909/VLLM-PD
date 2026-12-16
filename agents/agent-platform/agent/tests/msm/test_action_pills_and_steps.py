from pathlib import Path

import pytest

from domain.msm.graph import nodes, state
from panel_bundle import panel_bundle


def test_format_steps():
    calls = [
        {"tool": "get_machine_detail", "args": {"machine_id": "May11"}},
        {"tool": "get_calibration_plan", "args": {"year": 2026}},
        {"tool": "get_overview", "args": {}},
    ]
    steps = [nodes._format_step(c) for c in calls]
    assert len(steps) == 3
    assert "May11" in steps[0]
    assert "kế hoạch hiệu chuẩn" in steps[1].lower()
    assert "tổng hợp" in steps[2].lower()


@pytest.mark.parametrize("st,calls,entities,expected", [
    pytest.param({"linked": []},
                 [{"tool": "get_machine_detail", "args": {"machine_id": "May11"}}], [],
                 ["Lịch sử hiệu chuẩn May11", "Kế hoạch hiệu chuẩn May11", "Đổi trạng thái May11"],
                 id="machine-from-tool-args"),
    pytest.param({"linked": []},
                 [{"tool": "get_overview", "args": {}}], [],
                 ["Thiết bị quá hạn hiệu chuẩn", "Thiết bị sắp đến hạn trong 7 ngày", "Danh sách toàn bộ thiết bị"],
                 id="overview"),
    pytest.param({"linked": []},
                 [{"tool": "get_overview", "args": {}}], ["May11"],
                 ["Thiết bị quá hạn hiệu chuẩn", "Thiết bị sắp đến hạn trong 7 ngày", "Danh sách toàn bộ thiết bị"],
                 id="overview-ignores-stale-entity"),
    pytest.param({"linked": []},
                 [{"tool": "search_docs", "args": {"query": "hiệu chuẩn"}}], [],
                 ["Quy trình hiệu chuẩn nội bộ", "Cách phán định kết quả"],
                 id="docs"),
    pytest.param({"linked": []},
                 [{"tool": "get_calibration_plan", "args": {}}], ["May11"],
                 [],
                 id="entities-fallback-calibration-suppressed-when-stale"),
    pytest.param({"linked": []},
                 [{"tool": "get_msa_plan", "args": {}}], ["May11"],
                 [],
                 id="generic-suppressed-when-stale"),
    pytest.param({"linked": [], "targets": ["May11"]},
                 [{"tool": "get_calibration_plan", "args": {}}], ["May11"],
                 ["Nhập hiệu chuẩn cho May11", "Xem chi tiết máy May11"],
                 id="targets-fallback-calibration"),
    pytest.param({"linked": []}, [], [], [], id="empty"),
])
def test_build_pills_branches(st, calls, entities, expected):
    assert nodes._build_pills(st, calls, entities) == expected


def test_build_pills_skips_failed_and_clarify_calls():
    calls = [
        {"tool": "get_machine_detail", "args": {"machine_id": "May999"},
         "error": "NOT_FOUND",
         "clarify": {"field": "machine_id", "asked": "May999", "options": ["May11", "May12"]}},
        {"tool": "get_machine_detail", "args": {"machine_id": "May11"}},
    ]
    pills = nodes._build_pills({"calls": calls, "linked": []}, calls, [])
    assert pills, "successful call should still produce pills"
    assert not any("May999" in p for p in pills)


def test_build_pills_no_machine_pills_when_all_calls_failed():
    calls = [{"tool": "propose_change_status", "args": {"machine_id": "May999"},
              "error": "NOT_FOUND"}]
    pills = nodes._build_pills({"calls": calls, "linked": []}, calls, [])
    assert pills == []


def test_panel_steps_and_pills_contract():
    panel_js = panel_bundle()
    assert "renderSteps(d.steps)" in panel_js          # invoked from send's response block
    assert "renderPills(d.pills)" in panel_js
    assert "createElement('details')" in panel_js      # renderSteps element type
    assert '<summary class="steps-sum">[Chi tiết xử lý]</summary>' in panel_js
    assert 'type="button" class="pill"' in panel_js
    assert "this.send(btn.dataset.p, null, 'pill')" in panel_js


def test_pill_glove_sizing():
    panel_js = panel_bundle()
    assert "min-height: 38px" in panel_js
    assert "min-width: 80px" in panel_js


def test_steps_summary_focus_visible():
    panel_js = panel_bundle()
    assert ".steps-sum:focus-visible" in panel_js


def test_login_restores_chips():
    panel_js = panel_bundle()
    idx = panel_js.find("this.loginSuccess(d)")
    assert idx != -1
    assert "refreshContext" in panel_js[idx:idx + 200]


def test_starter_chips_hidden_on_send():
    panel_js = panel_bundle()
    assert "box.style.display = 'none'" in panel_js or "box.style.display = \"none\"" in panel_js
