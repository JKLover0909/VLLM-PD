import sqlite3

from src.auth.employee_directory import EmployeeDirectory


def _directory(tmp_path):
    path = tmp_path / "employees.sqlite"
    with sqlite3.connect(path) as connection:
        connection.execute(
            """CREATE TABLE employees (
                employee_id TEXT, full_name TEXT, company_email TEXT, gender TEXT,
                position TEXT, department TEXT, birth_date TEXT,
                marital_status TEXT, greeting TEXT, source_file TEXT,
                source_page INTEGER, imported_at TEXT
            )"""
        )
        connection.execute(
            """INSERT INTO employees VALUES (
                '123456', 'Test User', ' Person@Meiko.vn ', '', '', '', '', '',
                '', '', 1, ''
            )"""
        )
    return EmployeeDirectory(path)


def test_lookup_by_email_is_exact_case_insensitive_and_returns_employee_id(tmp_path):
    directory = _directory(tmp_path)
    employee = directory.lookup_by_email("  PERSON@MEIKO.VN ")
    assert employee and employee["id"] == "123456"
    assert directory.lookup_by_email("person@meiko.vn.attacker.example") is None
    assert directory.lookup_by_email("person@meiko.vn.evil") is None
    assert directory.lookup_by_email("") is None


def test_duplicate_directory_emails_fail_closed(tmp_path):
    directory = _directory(tmp_path)
    with sqlite3.connect(directory.db_path) as connection:
        connection.execute(
            "INSERT INTO employees VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("654321", "Another User", "person@meiko.vn", "", "", "", "", "", "", "", 1, ""),
        )
    assert directory.lookup_by_email("person@meiko.vn") is None


def test_lookup_by_email_returns_none_without_directory_file(tmp_path):
    assert EmployeeDirectory(tmp_path / "missing.sqlite").lookup_by_email("a@meiko.vn") is None
