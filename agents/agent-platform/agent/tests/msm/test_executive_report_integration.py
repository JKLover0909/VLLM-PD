from domain.msm.graph import nodes
from domain.msm.workflows import plan_workflow
from domain.msm.service import AgentService
from domain.msm.tools import registry, insight_tools
from domain.msm.insight.oracle_views import OracleUnavailable


def test_workflow_routes_executive_after_write_check():
    # Executive prompt routes to tool
    steps = plan_workflow("Báo cáo điều hành hiệu chuẩn thiết bị", [])
    assert steps == [{"tool": "get_executive_report", "args": {}}]

    # Japanese prompt routes with language="ja"
    ja_steps = plan_workflow("機器校正エグゼクティブレポート", [])
    assert ja_steps == [{"tool": "get_executive_report", "args": {"language": "ja"}}]

    # Write prompt containing keyword is not hijacked
    write_steps = plan_workflow("nhập báo cáo điều hành thiết bị", [])
    assert write_steps is None  # forwarded to write path


def test_call_record_keeps_artifact_and_pills():
    out = {
        "_artifact": {"report_type": "msm_executive_report", "id": "test-1"},
        "_pill_targets": [{"mid": "huyTest5", "action": "Nhập hiệu chuẩn cho huyTest5"}],
        "_llm": "summary",
    }
    rec = nodes._call_record("get_executive_report", {}, out)
    assert rec["artifact"]["id"] == "test-1"
    assert rec["pill_targets"][0]["action"] == "Nhập hiệu chuẩn cho huyTest5"


def test_build_pills_ignores_stale_entities():
    calls = [{
        "tool": "get_executive_report",
        "pill_targets": [{"mid": "huyTest5", "action": "Nhập hiệu chuẩn cho huyTest5"}],
    }]
    pills = nodes._build_pills({"entities": ["oldMachine"], "targets": ["oldMachine"]}, calls, ["oldMachine"])
    assert pills == ["Nhập hiệu chuẩn cho huyTest5"]


def test_tool_handles_oracle_unavailable():
    def mock_fail(*args, **kwargs):
        raise OracleUnavailable("DB down")
    res = insight_tools.get_executive_report(None, language="vi", _fetcher=mock_fail)
    assert res["error"] == "ORACLE_UNAVAILABLE"
    assert "Không thể kết nối" in res["message"]


def test_service_payload_includes_artifact():
    st = {
        "calls": [{"tool": "get_executive_report", "artifact": {"report_type": "msm_executive_report", "id": "test-1"}}],
    }
    payload = AgentService._payload(st)
    assert payload["artifact"] == {"report_type": "msm_executive_report", "id": "test-1"}


def test_service_payload_no_artifact():
    st = {"calls": [{"tool": "get_overview"}]}
    payload = AgentService._payload(st)
    assert payload["artifact"] is None


def test_get_urgent_actions_tool():
    def mock_fetch():
        return {
            "calibration_action": [
                {
                    "INSTRUMENT_ID": "EQ01",
                    "INSTRUMENT_NAME": "Thước cặp",
                    "DEPARTMENT_NAME": "QA",
                    "RISK_LEVEL": "HIGH",
                    "DAYS_TO_DUE": 5,
                    "ACTION_CODE": "ESCALATE",
                    "ACTION_TEXT": "Nhập kết quả",
                }
            ]
        }
    res = insight_tools.get_urgent_actions(None, language="vi", _fetcher=mock_fetch)
    assert "_view" in res
    assert res["_view"]["total"] == 1
    assert len(res["_pill_targets"]) == 1
    assert "Tổng cộng 1 việc" in res["_llm"]

    def mock_fail():
        raise OracleUnavailable("Down")
    res_fail = insight_tools.get_urgent_actions(None, _fetcher=mock_fail)
    assert res_fail["error"] == "ORACLE_UNAVAILABLE"


def test_get_workload_forecast_tool():
    def mock_fetch():
        return {
            "calibration_forecast": [
                {"FORECAST_MONTH": "2026-12", "EXPECTED_WORKLOAD": 15}
            ]
        }
    res = insight_tools.get_workload_forecast(None, language="vi", _fetcher=mock_fetch)
    assert "_view" in res
    assert res["_view"]["total"] == 12
    assert "dự báo tải hiệu chuẩn 12 tháng tới" in res["_llm"]

    def mock_fail():
        raise OracleUnavailable("Down")
    res_fail = insight_tools.get_workload_forecast(None, _fetcher=mock_fail)
    assert res_fail["error"] == "ORACLE_UNAVAILABLE"


def test_workflow_routes_urgent_and_forecast():
    # Urgent actions
    steps = plan_workflow("việc khẩn cấp cần làm", [])
    assert steps == [{"tool": "get_urgent_actions", "args": {}}]

    ja_urgent = plan_workflow("緊急タスクを確認", [])
    assert ja_urgent == [{"tool": "get_urgent_actions", "args": {"language": "ja"}}]

    # Forecast
    steps_fc = plan_workflow("dự báo 12 tháng", [])
    assert steps_fc == [{"tool": "get_workload_forecast", "args": {}}]

    ja_fc = plan_workflow("負荷予測を見せて", [])
    assert ja_fc == [{"tool": "get_workload_forecast", "args": {"language": "ja"}}]

    # Write prompts not hijacked
    assert plan_workflow("nhập việc khẩn cấp", []) is None
    assert plan_workflow("tạo dự báo 12 tháng", []) is None


def test_build_pills_supports_urgent_actions():
    calls = [{
        "tool": "get_urgent_actions",
        "pill_targets": [{"mid": "huyTest5", "action": "Nhập hiệu chuẩn cho huyTest5"}],
    }]
    pills = nodes._build_pills({}, calls, [])
    assert pills == ["Nhập hiệu chuẩn cho huyTest5"]
