from domain.abnormal import domain, models
from domain.abnormal.tools import TOOLS, get_daily_digest, get_stuck_reports, lookup
from domain.abnormal.tools.selection import select_tools


class _StubClient:
    def __init__(self, fail_stuck: bool = False):
        self.fail_stuck = fail_stuck
        self.calls = []

    def list_reports(self, abnormal="AB_PRODUCT_MKHC", condition=None, limit=16, offset=0):
        self.calls.append(("list", abnormal, condition, limit))
        if self.fail_stuck and condition and "<>" in str(condition.get("Progress", "")):
            raise RuntimeError("MES down")
        return []

    def count_reports(self, abnormal="AB_PRODUCT_MKHC", condition=None):
        return 0

    def get_form(self, form_id, category="Q0202-06", user_id=None):
        self.calls.append(("get_form", form_id, category))
        return {"Form_Id": form_id, "Form_Data": {}}


def test_category_for_q0202_07_and_direct_url():
    assert domain.category_for("Q0202-07-20261101-0001") == ("Q0202-07", "AB_MACHINE_MKHC")
    assert domain.category_for("Q0202-06-20261101-0001") == ("Q0202-06", "AB_PRODUCT_MKHC")
    assert "AB_MACHINE_MKHC" in domain.make_direct_url("Q0202-07-20261101-0001")
    assert "AB_MACHINE_MKHC" in models.make_direct_url("Q0202-07-20261101-0001")

    c = _StubClient()
    lookup.get_report_detail(c, form_id="Q0202-07-20261101-0001")
    assert c.calls[-1] == ("get_form", "Q0202-07-20261101-0001", "Q0202-07")
    lookup.search_reports(c, form_id="Q0202-07-20261101-0001")
    assert c.calls[-1][1] == "AB_MACHINE_MKHC"


def test_insight_tools_registered_and_selectable():
    assert "get_daily_digest" in TOOLS
    assert "get_stuck_reports" in TOOLS
    selected = select_tools("báo cáo tồn đọng bị kẹt")
    assert "get_stuck_reports" in selected


def test_get_stuck_reports_tool_surfaces_error():
    res = get_stuck_reports(_StubClient(fail_stuck=True))
    assert "error" in res
