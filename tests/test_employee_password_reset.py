import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from src.auth.employee_password_reset import PasswordResetService, ResetDeliveryError


KEY = b"synthetic-test-key-32-bytes-long!"


@pytest.fixture
def setup(tmp_path):
    clock = [1000.0]
    sent = []
    db = tmp_path / "reset.sqlite"
    service = PasswordResetService(db, KEY, lambda recipient, code: sent.append((recipient, code)), clock=lambda: clock[0], ttl_seconds=60, cooldown_seconds=30, max_attempts=3)
    return service, sent, clock, db


def test_issue_consume_once_and_no_plaintext_storage(setup):
    service, sent, _, db = setup
    assert service.request("synthetic-user", "fake@example.invalid") == 30
    assert len(sent) == 1
    code = sent[0][1]
    assert len(code) == 6 and code.isascii() and code.isdigit()
    with sqlite3.connect(db) as conn:
        row = conn.execute("SELECT * FROM employee_password_reset").fetchone()
    assert code not in str(row) and "synthetic-user" not in str(row)
    assert service.consume("synthetic-user", code) is True
    assert service.consume("synthetic-user", code) is False


def test_expiry_and_attempt_limit(setup):
    service, sent, clock, _ = setup
    service.request("a", "fake@example.invalid")
    code = sent[-1][1]
    for _ in range(3):
        assert not service.consume("a", "wrong")
    assert not service.consume("a", code)
    clock[0] += 30
    service.request("a", "fake@example.invalid")
    code = sent[-1][1]
    clock[0] += 60
    assert not service.consume("a", code)


def test_cooldown_applies_to_unknown_and_existing(setup):
    service, sent, clock, _ = setup
    assert service.request("missing", None) == 30
    assert service.request("missing", "fake@example.invalid") == 30
    assert not sent
    service.request("a", "fake@example.invalid")
    code = sent[-1][1]
    service.request("a", "fake@example.invalid")
    assert len(sent) == 1
    assert service.consume("a", code)
    service.request("a", "fake@example.invalid")
    assert len(sent) == 1
    clock[0] += 30
    service.request("a", "fake@example.invalid")
    assert len(sent) == 2


def test_sender_failure_keeps_old_code_and_allows_retry(tmp_path):
    sent = []
    fail = [False]
    def sender(recipient, code):
        if fail[0]:
            raise RuntimeError("synthetic delivery failure")
        sent.append(code)
    clock = [10.0]
    service = PasswordResetService(tmp_path / "db", KEY, sender, clock=lambda: clock[0], cooldown_seconds=5)
    service.request("a", "fake@example.invalid")
    clock[0] += 5
    fail[0] = True
    with pytest.raises(ResetDeliveryError):
        service.request("a", "fake@example.invalid")
    fail[0] = False
    assert service.consume("a", sent[0])


def test_atomic_single_use_across_connections(setup):
    service, sent, _, _ = setup
    service.request("a", "fake@example.invalid")
    code = sent[-1][1]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: service.consume("a", code), range(8)))
    assert sum(results) == 1


def test_reject_bad_configuration(tmp_path):
    with pytest.raises(ValueError):
        PasswordResetService(tmp_path / "db", b"short", lambda *_: None)
    with pytest.raises(ValueError):
        PasswordResetService(tmp_path / "db", KEY, lambda *_: None, max_attempts=0)
