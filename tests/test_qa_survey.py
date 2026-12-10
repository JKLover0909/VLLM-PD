"""Tests for the bilingual QA AI Agent needs survey API, storage, and admin gate."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from scripts.configure_qa_survey_admin import main as configure_admin_cli_main
from src.api.schemas import EmployeeResponse
from src.api.qa_survey import (
    QaSurveyStore,
    configure_admin_access_in_db,
    create_qa_survey_router,
)


def _sample_payload(*, lang: str = "ja", name: str = "Test Manager A", top3: list[str] | None = None) -> dict:
    return {
        "ui_language": lang,
        "respondent_name": name,
        "respondent_employee_id": "",
        "respondent_role": "manager",
        "respondent_role_other": "",
        "respondent_area": "5M1E / MSM",
        "answers": {
            "A1": ["5m1e", "msm", "abnormal", "other"],
            "A1_other": "Supplier audit",
            "A2_items": [
                "Tổng hợp báo cáo tuần từ nhiều file",
                "Theo dõi thiết bị sắp đến hạn hiệu chuẩn",
            ],
            "A3": ["multi_source_agg", "periodic_reports"],
            "A3_other": "",
            "A4_sources": ["qa_websites", "mes", "excel_shared"],
            "A4_sources_other": "",
            "A4_difficulty": "Mã thiết bị và mã công đoạn giữa Excel và web chưa thống nhất.",
            "A5": "Báo cáo tuần QA, báo cáo tháng cho ban giám đốc",
            "A6": "Tình trạng các vụ bất thường mở và hạn hiệu chuẩn thiết bị",
            "A7": "Xu hướng lệch kích thước lặp lại giữa các ca",
            "A8": ["iatf_16949", "customer_specific"],
            "A8_other": "",
            "B_ratings": {
                "B1": 5,
                "B2": 4,
                "B3": 5,
                "B4": 5,
                "B5": 4,
                "B6": 4,
                "B7": 3,
                "B8": 3,
                "B9": 2,
                "B10": 4,
            },
            "B_top3": top3 or ["B1", "B3", "B4"],
            "C1": ["qa_manager", "qa_engineer"],
            "C2": ["meibook_chat", "qa_web_widget", "scheduled_report"],
            "C3": ["vi", "ja", "bilingual_vi_ja"],
            "C4": ["read_only_qa", "draft_confirm"],
            "C4_other": "",
            "C5": "Tài liệu khiếu nại khách hàng nhạy cảm chỉ cấp quản lý QA được xem.",
            "C6": ["cite_source_time", "exact_100_match"],
            "C7": ["reduce_report_hours", "earlier_detection"],
            "C7_other": "",
            "extra_notes": "Ưu tiên làm thử trên mảng MSM và 5M1E trước.",
        },
    }


def _fake_verifier(valid_employees: dict[str, str]):
    def _verify(employee_id: str | None) -> EmployeeResponse:
        code = (employee_id or "").strip()
        if code not in valid_employees:
            raise HTTPException(
                status_code=403,
                detail={"code": "INVALID_EMPLOYEE_ID", "message": "Invalid employee ID"},
            )
        return EmployeeResponse(
            id=code,
            name=valid_employees[code],
            department="IT / AI",
            position="Engineer",
        )

    return _verify


def _build_client(
    tmp_path: Path,
    *,
    configure_admin: bool = True,
) -> tuple[TestClient, Path]:
    db_path = tmp_path / "qa_survey.sqlite"
    store = QaSurveyStore(db_path)
    if configure_admin:
        configure_admin_access_in_db(
            db_path,
            allowed_employee_ids=["999001"],
            admin_key="secret-passcode-test",
        )
    verifier = _fake_verifier(
        {
            "000000": "Guest",
            "999001": "Synthetic Owner",
            "999002": "Synthetic Colleague",
        }
    )
    app = FastAPI()
    app.include_router(
        create_qa_survey_router(
            store=store,
            employee_verifier=verifier,
            env={},
        )
    )
    return TestClient(app), db_path


def test_public_submission_validates_and_persists_without_employee_gate(tmp_path: Path):
    client, _ = _build_client(tmp_path)

    # Japanese manager without MKAC employee ID can submit directly.
    res = client.post("/api/surveys/qa/submissions", json=_sample_payload(lang="ja"))
    assert res.status_code == 201, res.text
    body = res.json()
    assert body["submission_id"]
    assert body["submitted_at"]

    # Rejects missing B rating or more than 3 items in B_top3.
    bad = _sample_payload()
    bad["answers"]["B_top3"] = ["B1", "B2", "B3", "B4"]
    res_bad = client.post("/api/surveys/qa/submissions", json=bad)
    assert res_bad.status_code == 422

    # Rejects unknown option codes.
    bad_opt = _sample_payload()
    bad_opt["answers"]["A1"] = ["unknown_code"]
    res_bad_opt = client.post("/api/surveys/qa/submissions", json=bad_opt)
    assert res_bad_opt.status_code == 422


def test_results_fail_closed_when_admin_not_configured(tmp_path: Path):
    client, _ = _build_client(tmp_path, configure_admin=False)
    res = client.get(
        "/api/surveys/qa/results",
        headers={
            "X-Survey-Employee-Id": "999001",
            "X-Survey-Admin-Key": "secret-passcode-test",
        },
    )
    assert res.status_code == 503
    assert res.json()["detail"]["code"] == "QA_SURVEY_RESULTS_NOT_CONFIGURED"


def test_results_require_both_allowlisted_employee_and_passcode(tmp_path: Path):
    client, _ = _build_client(tmp_path)
    client.post("/api/surveys/qa/submissions", json=_sample_payload(lang="ja", name="Respondent 1"))
    client.post(
        "/api/surveys/qa/submissions",
        json=_sample_payload(lang="vi", name="Respondent 2", top3=["B3", "B4", "B6"]),
    )

    # 1. Right employee, wrong passcode -> 403
    r_wrong_key = client.get(
        "/api/surveys/qa/results",
        headers={"X-Survey-Employee-Id": "999001", "X-Survey-Admin-Key": "wrong-key"},
    )
    assert r_wrong_key.status_code == 403

    # 2. Valid colleague employee (not allowlisted) WITH right passcode -> 403
    r_other_emp = client.get(
        "/api/surveys/qa/results",
        headers={"X-Survey-Employee-Id": "999002", "X-Survey-Admin-Key": "secret-passcode-test"},
    )
    assert r_other_emp.status_code == 403

    # 3. Guest 000000 WITH right passcode -> 403
    r_guest = client.get(
        "/api/surveys/qa/results",
        headers={"X-Survey-Employee-Id": "000000", "X-Survey-Admin-Key": "secret-passcode-test"},
    )
    assert r_guest.status_code == 403

    # 4. Allowlisted employee + right passcode -> 200 with aggregated priorities & exports
    headers = {
        "X-Survey-Employee-Id": "999001",
        "X-Survey-Admin-Key": "secret-passcode-test",
    }
    verify_res = client.post(
        "/api/surveys/qa/admin/verify",
        json={"employee_id": "999001", "admin_key": "secret-passcode-test"},
    )
    assert verify_res.status_code == 200
    assert verify_res.json()["authorized"] is True

    r_ok = client.get("/api/surveys/qa/results", headers=headers)
    assert r_ok.status_code == 200
    data = r_ok.json()
    assert data["total_submissions"] == 2
    assert data["by_language"] == {"ja": 1, "vi": 1}

    # B3 and B4 both have rating 5 in both submissions AND 2/2 Top-3 votes -> top of priority ranking
    ranking_ids = [item["code"] for item in data["b_priority_ranking"]]
    assert set(ranking_ids[:2]) == {"B3", "B4"}
    top_item = data["b_priority_ranking"][0]
    assert top_item["mean"] == pytest.approx(5.0)
    assert top_item["top3_count"] == 2

    # CSV export includes UTF-8 BOM for Excel compatibility
    csv_res = client.get("/api/surveys/qa/export?format=csv&lang=vi", headers=headers)
    assert csv_res.status_code == 200
    assert csv_res.content.startswith(b"\xef\xbb\xbf")
    assert "Respondent 1" in csv_res.content.decode("utf-8-sig")

    # Markdown report export works
    md_res = client.get("/api/surveys/qa/export?format=markdown&lang=vi", headers=headers)
    assert md_res.status_code == 200
    assert "B3" in md_res.text


def test_admin_can_save_local_bilingual_note_without_external_calls(tmp_path: Path):
    client, _ = _build_client(tmp_path)
    sub = client.post("/api/surveys/qa/submissions", json=_sample_payload(lang="ja")).json()
    headers = {
        "X-Survey-Employee-Id": "999001",
        "X-Survey-Admin-Key": "secret-passcode-test",
    }

    r1 = client.put(
        f"/api/surveys/qa/submissions/{sub['submission_id']}/notes",
        headers=headers,
        json={"admin_note": "Bản tóm tắt tiếng Việt cho cuộc họp chốt hướng."},
    )
    assert r1.status_code == 200
    assert r1.json()["admin_note"] == "Bản tóm tắt tiếng Việt cho cuộc họp chốt hướng."

    results = client.get("/api/surveys/qa/results", headers=headers).json()
    assert results["submissions"][0]["admin_note"] == "Bản tóm tắt tiếng Việt cho cuộc họp chốt hướng."


def test_admin_cli_persists_hashed_key_from_stdin(tmp_path: Path, monkeypatch, capsys):
    import io

    db_path = tmp_path / "cli_survey.sqlite"
    monkeypatch.setattr("sys.stdin", io.StringIO("synthetic-passcode-99\n"))
    rc = configure_admin_cli_main(
        ["--db", str(db_path), "--employee-id", "999001", "--key-stdin"]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "synthetic-passcode-99" not in out
    store = QaSurveyStore(db_path)
    cfg = store.load_admin_config()
    assert cfg is not None
    assert cfg["allowed_employee_ids"] == {"999001"}