"""A3 D5: the code-built ``kind:"stats"`` overview view and the narrow get_overview route."""
from domain.fivem1e import reports, views
from domain.fivem1e.tools.lookup import get_overview
from fivem1e_fakes import REPORTS, FakeClient

GROUPS = {
    "rank": reports.count_reports(REPORTS, "rank"),
    "drbfm": reports.count_reports(REPORTS, "drbfm"),
    "waiting_step": reports.count_reports(REPORTS, "waiting_step"),
    "waiting_by_department": reports.count_reports(
        reports.filter_reports(REPORTS, waiting=True), "department"),
}

def test_overview_kpis_equal_count_reports():
    view = views.overview_stats(len(REPORTS), GROUPS, truncated=False)
    rank = {g["value"]: g["count"] for g in GROUPS["rank"]["groups"]}
    drbfm = {g["value"]: g["count"] for g in GROUPS["drbfm"]["groups"]}
    expected = {
        "total": len(REPORTS),
        "waiting": sum(g["count"] for g in GROUPS["waiting_step"]["groups"]
                       if g["value"] != "Không có bước chờ"),
        "rank_a": rank.get("A", 0),
        "drbfm_yes": drbfm.get("Có", 0),
    }
    assert {kpi["key"]: kpi["value"] for kpi in view["kpis"]} == expected
    assert view["kind"] == "stats" and view["title"] == "Tổng quan 5M1E"

def test_overview_has_honest_waiting_limitation():
    view = views.overview_stats(len(REPORTS), GROUPS, truncated=False)
    blob = str(view).lower()
    assert "stuck" not in blob
    assert view["limitations"] == [__import__(
        "domain.fivem1e.tools.lookup", fromlist=["WAITING_NOTE"]).WAITING_NOTE]
    assert "bị kẹt" in view["limitations"][0]  # the required denial, not a claim

def test_chart_rows_shape():
    view = views.overview_stats(len(REPORTS), GROUPS, truncated=False)
    assert [c["id"] for c in view["charts"]] == [
        "waiting-by-department", "waiting-by-step"]
    for chart in view["charts"]:
        assert chart["label_key"] == "value" and chart["value_key"] == "count"
        assert all(set(row) == {"value", "count"} for row in chart["rows"])
        assert all(isinstance(row["count"], int) for row in chart["rows"])

def test_chart_rows_capped():
    groups = dict(GROUPS)
    groups["waiting_step"] = {"groups": [
        {"value": str(i), "count": i} for i in range(15)] + [
        {"value": "Không có bước chờ", "count": 99}]}
    view = views.overview_stats(len(REPORTS), groups, truncated=False)
    assert len(view["charts"][1]["rows"]) == views.STATS_GROUP_LIMIT == 10
    assert {k["key"]: k["value"] for k in view["kpis"]}["waiting"] == sum(range(15))
    assert all(row["value"] != "Không có bước chờ" for row in view["charts"][1]["rows"])


def test_waiting_kpi_counts_all_groups_not_only_chart_rows():
    groups = dict(GROUPS)
    groups["waiting_step"] = {"groups": [
        {"value": str(i), "count": i} for i in range(15)]}
    view = views.overview_stats(len(REPORTS), groups, truncated=False)
    assert {k["key"]: k["value"] for k in view["kpis"]}["waiting"] == sum(range(15))
    assert len(view["charts"][1]["rows"]) == views.STATS_GROUP_LIMIT

def test_stats_view_truncated_note():
    view = views.overview_stats(len(REPORTS), GROUPS, truncated=True)
    assert view["truncated"] is True and view["note"] == views.TRUNCATED_NOTE

def test_get_overview_tool_attaches_stats_view():
    result = get_overview(FakeClient())
    assert result["total"] == len(REPORTS)
    assert result["_view"]["kind"] == "stats"
    assert result["population"] == len(REPORTS)
    assert "xem tong quan" not in result  # no tool echoes the question

def test_overview_route_is_narrow():
    from domain.fivem1e.intents import plan_tool_calls

    def tools(question):
        return [c["tool"] for c in plan_tool_calls(question, [])]

    assert tools("Xem tổng quan báo cáo 5M1E") == ["get_overview"]
    assert tools("Xem tổng quan") == ["get_overview"]
    assert tools("Đếm báo cáo theo hạng") != ["get_overview"]
    assert tools("Chi tiết PCB_5M1E_20260511_0165") == []
    assert [c["tool"] for c in plan_tool_calls("Tổng quan", [], broad=True)] == ["get_overview"]


def test_overview_route_loses_no_filter():
    """Reviewer regression: an overview phrase with a filter keeps the pre-A3 filtered list call."""
    from domain.fivem1e.intents import plan_tool_calls

    assert plan_tool_calls("Xem tổng quan báo cáo hạng A", []) == [
        {"tool": "list_reports", "args": {"rank": "A"}}]
    assert plan_tool_calls("Xem tổng quan báo cáo bộ phận C04", []) == [
        {"tool": "list_reports", "args": {"department": "C04"}}]
    assert plan_tool_calls("Xem tổng quan báo cáo bước 16", []) == [
        {"tool": "list_reports_by_step", "args": {"step_id": 16, "status": "1"}}]
    assert plan_tool_calls("Tổng quan bộ phận", []) != [{"tool": "get_overview", "args": {}}]
    assert plan_tool_calls("Xem tổng quan", []) == [{"tool": "get_overview", "args": {}}]


def test_step_label_is_human():
    from domain.fivem1e.streaming import step_label
    assert step_label("get_overview") == "Xem tổng quan báo cáo 5M1E"


def test_stats_view_transport_boundary():
    from domain.fivem1e import views as view_store
    assert "get_overview" not in view_store.VIEW_TOOLS
    result = get_overview(FakeClient())
    view = result.pop("_view")
    assert view["kind"] == "stats" and "_view" not in result
    assert "views" not in result   # added only in service.py done.result
