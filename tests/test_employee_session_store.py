import sqlite3

import pytest

from src.auth.employee_session_store import EmployeeSessionStore


def test_persistence_hashes_csrf_and_revocation(tmp_path):
    db = tmp_path / "sessions.sqlite"
    first = EmployeeSessionStore(db, clock=lambda: 1000)
    second = EmployeeSessionStore(db, clock=lambda: 1001)
    issued = first.create("test-employee", ttl_seconds=60)
    other = first.create("test-employee", ttl_seconds=60)
    assert issued.token != other.token
    assert issued.csrf_token != other.csrf_token
    session = second.get(issued.token, revalidate=lambda employee: employee == "test-employee")
    assert session.employee_id == "test-employee"
    assert second.validate_csrf(issued.token, issued.csrf_token, revalidate=lambda _: True)
    assert not second.validate_csrf(issued.token, other.csrf_token, revalidate=lambda _: True)
    assert not second.validate_csrf(issued.token, "wrong", revalidate=lambda _: True)
    with sqlite3.connect(db) as connection:
        rows = repr(connection.execute("SELECT * FROM employee_sessions").fetchall())
    assert issued.token not in rows and issued.csrf_token not in rows
    assert second.revoke(issued.token)
    assert not first.revoke(issued.token)
    assert first.get(issued.token, revalidate=lambda _: True) is None
    assert first.get(other.token, revalidate=lambda _: True) is not None


def test_expiry_revalidation_and_invalid_inputs(tmp_path):
    now = [1000]
    store = EmployeeSessionStore(tmp_path / "sessions.sqlite", clock=lambda: now[0])
    issued = store.create("test-employee", ttl_seconds=10)
    assert store.get(issued.token, revalidate=lambda _: False) is None
    assert not store.validate_csrf(issued.token, issued.csrf_token, revalidate=lambda _: False)
    assert store.get("", revalidate=lambda _: True) is None
    assert store.get("☃", revalidate=lambda _: True) is None
    now[0] = 1010
    assert store.get(issued.token, revalidate=lambda _: True) is None
    assert not store.validate_csrf(issued.token, issued.csrf_token, revalidate=lambda _: True)
    with pytest.raises(ValueError):
        store.create("", ttl_seconds=10)
    with pytest.raises(ValueError):
        store.create("test-employee", ttl_seconds=0)
    with pytest.raises(TypeError):
        store.get(issued.token)


def test_revalidation_errors_fail_closed(tmp_path):
    store = EmployeeSessionStore(tmp_path / "sessions.sqlite")
    issued = store.create("test-employee", ttl_seconds=10)

    def unavailable(_employee):
        raise RuntimeError("directory unavailable")

    assert store.get(issued.token, revalidate=unavailable) is None
    assert not store.validate_csrf(issued.token, issued.csrf_token, revalidate=unavailable)


def test_revoke_for_employee_clears_only_that_employee_sessions(tmp_path):
    store = EmployeeSessionStore(tmp_path / "sessions.sqlite", clock=lambda: 1000)
    first = store.create("123456", ttl_seconds=60)
    second = store.create("123456", ttl_seconds=60)
    other = store.create("654321", ttl_seconds=60)
    assert store.revoke_for_employee("123456") == 2
    assert store.get(first.token, revalidate=lambda _: True) is None
    assert store.get(second.token, revalidate=lambda _: True) is None
    assert store.get(other.token, revalidate=lambda _: True) is not None
