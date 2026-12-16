"""Unit tests cho Step Formatting và Action Pills."""
from __future__ import annotations

from pathlib import Path
from domain.abnormal.graph.nodes import _format_step, _build_pills
from panel_bundle import panel_bundle


def test_format_steps():
    calls = [
        {"tool": "search_reports", "args": {"form_id": "Q0202-06-20261027-0007"}},
        {"tool": "get_report_detail", "args": {"form_id": "Q0202-06-20261027-0007"}},
        {"tool": "lookup_process", "args": {"keyword": "AOI"}},
        {"tool": "navigate_page", "args": {"target": "product_list"}},
    ]
    steps = [_format_step(c) for c in calls]
    assert len(steps) == 4
    assert "Q0202-06-20261027-0007" in steps[0]
    assert "Q0202-06-20261027-0007" in steps[1]
    assert "AOI" in steps[2]
    assert "product_list" in steps[3]


def test_build_pills_with_form_id():
    calls = [{"tool": "get_report_detail", "args": {"form_id": "Q0202-06-20261027-0007"}}]
    pills = _build_pills(calls)
    assert len(pills) == 3
    assert all("Q0202-06-20261027-0007" in p for p in pills)


def test_build_pills_default():
    pills = _build_pills([])
    assert len(pills) == 3
    assert "Bản tin sự cố hôm nay" in pills


def test_panel_steps_and_pills_contract():
    panel_text = panel_bundle()
    assert "this.renderSteps(d.steps)" in panel_text
    assert "this.renderPills(d.pills)" in panel_text
    assert "<summary class=\"steps-sum\">[Chi tiết xử lý]</summary>" in panel_text
    assert "type=\"button\" class=\"pill\"" in panel_text
    assert "this.send(btn.dataset.p, null, 'pill')" in panel_text
