"""Fidelity checks: missing MES fields must not be replaced with invented defaults.

Covers:
- insight/stuck.py: level/step/pic stay empty when MES rows lack them.
- prompts.py: Form_Id link category follows category_for (Q0202-07 -> machine).
- insight/digest.py: level_counts only uses KB-sanctioned levels (S/S-1/A/B-1/B-2).
"""
import datetime as dt

from domain.abnormal.insight.digest import build_digest
from domain.abnormal.insight.stuck import get_stuck_reports
from domain.abnormal.prompts import SYSTEM_PROMPT
from domain.abnormal.tools.insight_tools import get_stuck_reports as tool_get_stuck_reports


def _days_ago(days: int) -> str:
    return (dt.datetime.now() - dt.timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")


class _FakeClient:
    def __init__(self, product_rows=None, machine_rows=None):
        self._product_rows = product_rows or []
        self._machine_rows = machine_rows or []

    def get_product_reports(self, limit=50):
        return self._product_rows

    def get_machine_reports(self, limit=50):
        return self._machine_rows


def test_stuck_product_missing_fields_not_invented():
    row = {
        "Form_Id": "Q0202-06-20261118-0001",
        "Progress": "30%",
        "Create_Date": _days_ago(6),
        # Abnormal_Level, Current_Step, Full_Name missing
    }
    stuck = get_stuck_reports(_FakeClient(product_rows=[row]), max_limit=50)
    assert len(stuck) == 1
    item = stuck[0]
    assert item["level"] == ""
    assert item["step"] == ""
    assert item["pic"] == ""
    assert item["priority"] == 3  # unknown level -> existing default branch
    assert item["reason"].startswith("Báo cáo tồn đọng")
    assert "cấp  " not in item["reason"]
    assert "Chưa phân công" not in str(stuck)


def test_stuck_known_level_priority_kept():
    row = {
        "Form_Id": "Q0202-06-20261125-0001",
        "Abnormal_Level": "S",
        "Progress": "10%",
        "Create_Date": _days_ago(1),
    }
    stuck = get_stuck_reports(_FakeClient(product_rows=[row]))
    assert stuck[0]["priority"] == 1
    assert stuck[0]["level"] == "S"
    assert stuck[0]["reason"].startswith("Báo cáo cấp S")


def test_stuck_machine_missing_fields_not_invented():
    row = {
        "Form_Id": "Q0202-07-20261119-0001",
        "Progress": "50%",
        "Create_Date": _days_ago(3),
        "Machine_Name": "CNC-01",
        "Step_Name": "Giai đoạn Bước 1",
        # Abnormal_Level, Current_Step, Full_Name missing
    }
    stuck = get_stuck_reports(_FakeClient(machine_rows=[row]))
    assert len(stuck) == 1
    item = stuck[0]
    assert item["level"] == ""
    assert item["step"] == ""
    assert item["pic"] == ""
    assert "Chưa phân công" not in str(stuck)


class _ToolClient:
    """Fake MES client cho tool wrapper: đọc qua list_reports(abnormal=...)."""

    def __init__(self, product_rows=None, machine_rows=None):
        self._rows = {"AB_PRODUCT_MKHC": product_rows or [], "AB_MACHINE_MKHC": machine_rows or []}

    def list_reports(self, abnormal="AB_PRODUCT_MKHC", condition=None, limit=16, offset=0):
        return self._rows.get(abnormal, [])


def test_stuck_tool_wrapper_missing_fields_not_invented():
    row = {
        "Form_Id": "Q0202-06-20261122-0001",
        "Progress": "40%",
        "Create_Date": _days_ago(3),
        # Abnormal_Level, Current_Step, Full_Name missing
    }
    res = tool_get_stuck_reports(_ToolClient(product_rows=[row]))
    assert res["stuck_count"] == 1
    item = res["stuck_items"][0]
    assert item["level"] == ""
    assert item["step"] == ""
    assert item["pic"] == ""
    assert item["priority"] == 3
    assert "Chưa phân công" not in str(res)


def test_system_prompt_category_follows_form_id_prefix():
    assert "/ABNORMAL/AB_PRODUCT_MKHC?formid=" not in SYSTEM_PROMPT
    assert "Q0202-07" in SYSTEM_PROMPT
    assert "category_for" in SYSTEM_PROMPT
    assert "AB_MACHINE_MKHC" in SYSTEM_PROMPT


def test_digest_level_counts_kb_only_and_other():
    rows = [
        {"Form_Id": "F1", "Progress": "10%", "Abnormal_Level": "S"},
        {"Form_Id": "F2", "Progress": "20%", "Abnormal_Level": "X"},
        {"Form_Id": "F3", "Progress": "30%"},
    ]
    digest = build_digest(_FakeClient(product_rows=rows))
    counts = digest["level_counts"]
    assert set(counts) == {"S", "S-1", "A", "B-1", "B-2", "C-1", "C-2", "other"}
    assert "C" not in counts
    assert "C1" not in counts
    assert counts["S"] == 1
    assert counts["other"] == 2
    assert digest["total_active"] == 3
