import sqlite3

from scripts.upsert_employee_directory import plan


def _db(tmp_path):
    c = sqlite3.connect(tmp_path / "e.sqlite")
    c.execute("""CREATE TABLE employees (employee_id TEXT PRIMARY KEY,
        full_name TEXT, department TEXT, company_email TEXT)""")
    c.execute("INSERT INTO employees VALUES ('000001','Nguyen Van An','AI','an.nguyenvan@meiko.vn')")
    return c


def test_inserts_new_keeps_same_and_reports_conflicts(tmp_path):
    c = _db(tmp_path)
    rows = [
        {"employee_id": "000001", "full_name": "Nguyen Van An", "department": "AI"},
        {"employee_id": "000002", "full_name": "Tran Binh", "department": "AGV"},
        {"employee_id": "000001", "full_name": "Other Name", "department": "AGV"},
        {"employee_id": "000003", "full_name": "Le An Nguyen Van", "department": "AGV"},
        {"employee_id": "12", "full_name": "Bad Id", "department": "AGV"},
    ]
    result = plan(c, rows)
    assert [r[0] for r in result["insert"]] == ["000002", "000003"]
    assert result["same"] == ["000001"]
    reasons = dict(result["conflict"])
    assert reasons["000001"] == "invalid or duplicate input"
    assert "12" in reasons


def test_email_collision_is_reported_not_overwritten(tmp_path):
    c = _db(tmp_path)
    result = plan(c, [{"employee_id": "000009", "full_name": "Nguyen Van An", "department": "AGV"}])
    assert result["insert"] == []
    assert result["conflict"] == [("000009", "email collision")]
