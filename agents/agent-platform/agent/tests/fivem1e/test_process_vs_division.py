"""C1: the Department catalog (B01/C04/...) is a process (công đoạn) catalog, not divisions.

Design: docs/superpowers/designs/2026-11-25-fivem1e-grounded-insight-design.md rev 2, Tier A.
"""
from domain.fivem1e import fields, reports, views
from domain.fivem1e.intents import plan_tool_calls
from domain.fivem1e.prompts import SYSTEM_PROMPT
from domain.fivem1e.tools import TOOLS
from fivem1e_fakes import REPORTS


def test_waiting_question_still_routes_to_department_count():
    assert plan_tool_calls("bộ phận nào tồn đọng nhiều nhất", []) == [
        {"tool": "count_reports", "args": {"group_by": "department", "waiting": True}}
    ]


def test_fields_documents_departments_as_process_catalog():
    assert fields.PROCESSES is fields.DEPARTMENTS
    assert "công đoạn" in (fields.__doc__ or "")


def test_summarize_returns_process_name_beside_department_name():
    out = reports.summarize(REPORTS[0])
    assert out["process_name"] == "Ép / Pressing"
    assert out["department_name"] == "Ép / Pressing"


def test_overview_chart_labels_processes_not_divisions():
    view = views.overview_stats(2, {
        "rank": {"groups": []},
        "drbfm": {"groups": []},
        "waiting_step": {"groups": [{"value": "16", "count": 1}]},
        "waiting_by_department": {"groups": [{"value": "Ép / Pressing", "count": 1}]},
    }, False)
    chart = next(c for c in view["charts"] if c["id"] == "waiting-by-department")
    assert chart["title"] == "Đang chờ theo công đoạn"


def test_tool_descriptions_name_the_process_catalog():
    assert "công đoạn" in TOOLS["lookup_department"]["description"]
    assert "công đoạn" in TOOLS["count_reports"]["description"]


def test_prompt_tells_the_model_department_is_a_process():
    assert "công đoạn" in SYSTEM_PROMPT
