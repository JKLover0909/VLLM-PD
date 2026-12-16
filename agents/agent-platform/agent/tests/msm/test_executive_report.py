from domain.msm.insight import executive_report


def test_compliance_calculation():
    rows = [
        {"IS_ACTIVE": "Y", "IS_ARCHIVE": "N", "CALIBRATION_STATUS_CALC": "Not due yet", "IS_OVERDUE": "N"},
        {"IS_ACTIVE": "Y", "IS_ARCHIVE": "N", "CALIBRATION_STATUS_CALC": "Overdue", "IS_OVERDUE": "Y"},
        {"IS_ACTIVE": "N", "IS_ARCHIVE": "N", "CALIBRATION_STATUS_CALC": "Overdue", "IS_OVERDUE": "Y"},  # inactive
        {"IS_ACTIVE": "Y", "IS_ARCHIVE": "N", "CALIBRATION_STATUS_CALC": "No need calibration", "IS_OVERDUE": "N"},  # excluded
    ]
    kpis = executive_report.compute_compliance_kpis(rows, "vi")
    assert kpis["total_eligible"] == 2
    assert kpis["compliant"] == 1
    assert kpis["overdue"] == 1
    assert kpis["compliance_rate"] == "50,0%"


def test_compliance_zero_denominator():
    kpis = executive_report.compute_compliance_kpis([], "vi")
    assert kpis["compliance_rate"] == "—"


def test_forecast_summing_across_departments_no_carryover_double():
    rows = [
        {"FORECAST_MONTH": "2026-11", "DEPARTMENT_NAME": "AOI", "EXPECTED_WORKLOAD": 10, "OVERDUE_CARRYOVER": 9, "EXPECTED_DUE_COUNT": 1},
        {"FORECAST_MONTH": "2026-11", "DEPARTMENT_NAME": "XRAY", "EXPECTED_WORKLOAD": 4, "OVERDUE_CARRYOVER": 4, "EXPECTED_DUE_COUNT": 0},
        {"FORECAST_MONTH": "2026-12", "DEPARTMENT_NAME": "AOI", "EXPECTED_WORKLOAD": 4, "OVERDUE_CARRYOVER": 0, "EXPECTED_DUE_COUNT": 4},
    ]
    chart = executive_report.build_forecast_chart(rows, current_month="2026-11")
    assert len(chart["rows"]) == 12
    # Month 0: 10 + 4 = 14 (not re-adding carryover)
    assert chart["rows"][0]["month"] == "11/2026"
    assert chart["rows"][0]["count"] == 14
    assert chart["rows"][1]["month"] == "12/2026"
    assert chart["rows"][1]["count"] == 4


def test_urgent_actions_sorting_and_pills():
    actions = [
        {"INSTRUMENT_ID": "completeOverdue", "RISK_LEVEL": "MEDIUM", "DAYS_TO_DUE": 22, "ACTION_CODE": "NO_PENDING_RECORD", "ACTION_TEXT": "Chưa có dòng pending", "DEPARTMENT_NAME": "CUTTING", "INSTRUMENT_NAME": "M1"},
        {"INSTRUMENT_ID": "Mat11", "RISK_LEVEL": "HIGH", "DAYS_TO_DUE": -101, "ACTION_CODE": "ESCALATE", "ACTION_TEXT": "Quá hạn; escalate", "DEPARTMENT_NAME": "LASER", "INSTRUMENT_NAME": "M2"},
        {"INSTRUMENT_ID": "huyTest5", "RISK_LEVEL": "HIGH", "DAYS_TO_DUE": -374, "ACTION_CODE": "ESCALATE", "ACTION_TEXT": "Quá hạn; escalate", "DEPARTMENT_NAME": "LASER", "INSTRUMENT_NAME": "M3"},
        {"INSTRUMENT_ID": "huyTest6", "RISK_LEVEL": "LOW", "DAYS_TO_DUE": 41, "ACTION_CODE": "PREPARE_DOCS", "ACTION_TEXT": "Bổ sung chứng từ", "DEPARTMENT_NAME": "ANNEAL", "INSTRUMENT_NAME": "M4"},
    ]
    table, pills = executive_report.build_urgent_actions(actions, "vi")
    # Top 3 pills sorted by HIGH first, then DAYS_TO_DUE ascending (-374, then -101, then 22)
    assert [p["mid"] for p in pills] == ["huyTest5", "Mat11", "completeOverdue"]
    assert pills[0]["action"] == "Nhập hiệu chuẩn cho huyTest5"
    assert pills[1]["action"] == "Nhập hiệu chuẩn cho Mat11"
    assert pills[2]["action"] == "Xem chi tiết máy completeOverdue"


def test_full_artifact_structure():
    mock_data = {
        "data_as_of": [{"AS_OF_DATE": "2026-11-19"}],
        "equipment_status": [{"IS_ACTIVE": "Y", "IS_ARCHIVE": "N", "CALIBRATION_STATUS_CALC": "Overdue", "IS_OVERDUE": "Y", "DEPARTMENT_NAME": "AOI"}],
        "calibration_action": [{"INSTRUMENT_ID": "M1", "RISK_LEVEL": "HIGH", "DAYS_TO_DUE": -10, "ACTION_CODE": "ESCALATE", "ACTION_TEXT": "Overdue", "DEPARTMENT_NAME": "AOI", "INSTRUMENT_NAME": "M1"}],
        "calibration_forecast": [{"FORECAST_MONTH": "2026-11", "EXPECTED_WORKLOAD": 1, "DEPARTMENT_NAME": "AOI"}],
    }
    artifact, pills, digest = executive_report.build_executive_report(fetcher=lambda: mock_data, language="vi")
    assert artifact["report_type"] == "msm_executive_report"
    assert len(artifact["kpis"]) == 4
    assert len(artifact["charts"]) == 1
    assert len(artifact["matrices"]) == 1
    assert len(artifact["sections"]) == 1
    assert "observations" in artifact
    assert "governance" in artifact
    assert "limitations" in artifact


def test_build_executive_report_default_fetcher(monkeypatch):
    mock_data = {
        "data_as_of": [{"AS_OF_DATE": "2026-11-19"}],
        "equipment_status": [],
        "calibration_action": [],
        "calibration_forecast": [],
    }
    from domain.msm.insight import oracle_views
    monkeypatch.setattr(oracle_views, "fetch_all_views", lambda: mock_data)
    artifact, pills, digest = executive_report.build_executive_report(language="vi")
    assert artifact["report_type"] == "msm_executive_report"


def test_department_matrix():
    rows = [
        {"DEPARTMENT_NAME": "AOI", "IS_ACTIVE": "Y", "IS_ARCHIVE": "N", "CALIBRATION_STATUS_CALC": "Overdue", "IS_OVERDUE": "Y"},
        {"DEPARTMENT_NAME": "AOI", "IS_ACTIVE": "Y", "IS_ARCHIVE": "N", "CALIBRATION_STATUS_CALC": "Not due yet", "IS_OVERDUE": "N"},
        {"DEPARTMENT_NAME": "XRAY", "IS_ACTIVE": "Y", "IS_ARCHIVE": "N", "CALIBRATION_STATUS_CALC": "Overdue", "IS_OVERDUE": "Y"},
        {"DEPARTMENT_NAME": "INACTIVE_DEPT", "IS_ACTIVE": "N", "IS_ARCHIVE": "N", "CALIBRATION_STATUS_CALC": "Overdue", "IS_OVERDUE": "Y"},
    ]
    matrix = executive_report.build_department_matrix(rows, "vi")
    assert matrix["id"] == "dept_overdue_heatmap"
    assert matrix["heatmap"] is True
    assert matrix["max_value"] == 100
    assert len(matrix["rows"]) == 2
    # XRAY has 100% overdue (1/1), AOI has 50% overdue (1/2)
    assert matrix["rows"][0]["label"] == "XRAY"
    assert matrix["rows"][0]["values"] == [100.0]
    assert matrix["rows"][1]["label"] == "AOI"
    assert matrix["rows"][1]["values"] == [50.0]


def test_ja_localization():
    rows = [
        {"IS_ACTIVE": "Y", "IS_ARCHIVE": "N", "CALIBRATION_STATUS_CALC": "Not due yet", "IS_OVERDUE": "N"},
        {"IS_ACTIVE": "Y", "IS_ARCHIVE": "N", "CALIBRATION_STATUS_CALC": "Overdue", "IS_OVERDUE": "Y"},
    ]
    kpis = executive_report.compute_compliance_kpis(rows, "ja")
    # JA uses dot notation
    assert kpis["compliance_rate"] == "50.0%"

    actions = [
        {"INSTRUMENT_ID": "M1", "RISK_LEVEL": "HIGH", "DAYS_TO_DUE": -10, "ACTION_CODE": "ESCALATE", "ACTION_TEXT": "Overdue", "DEPARTMENT_NAME": "AOI", "INSTRUMENT_NAME": "M1"},
        {"INSTRUMENT_ID": "M2", "RISK_LEVEL": "MEDIUM", "DAYS_TO_DUE": 5, "ACTION_CODE": "NO_PENDING_RECORD", "ACTION_TEXT": "No pending", "DEPARTMENT_NAME": "AOI", "INSTRUMENT_NAME": "M2"},
        {"INSTRUMENT_ID": "M3", "RISK_LEVEL": "LOW", "DAYS_TO_DUE": 20, "ACTION_CODE": "PREPARE_DOCS", "ACTION_TEXT": "Docs", "DEPARTMENT_NAME": "AOI", "INSTRUMENT_NAME": "M3"},
    ]
    table, pills = executive_report.build_urgent_actions(actions, "ja")
    assert pills[0]["action"] == "M1の校正結果を入力"
    assert pills[1]["action"] == "M2の詳細を確認"
    assert pills[2]["action"] == "M3の書類を補足"
    assert table["title"] == "緊急アクションリスト（要対応）"
    assert "機器ID" in table["columns"]
