from types import SimpleNamespace
import pytest
from fastapi import HTTPException
from src.api import main

def request(ip='203.0.113.9'):
    return SimpleNamespace(headers={'x-forwarded-for': ip}, client=None)

def test_success_not_counted_and_failures_return_wait_time(monkeypatch):
    main._password_auth_events.clear()
    for _ in range(20):
        main._password_auth_rate_limit(request(), 'login', 'one@example.test')
    for _ in range(8):
        main._password_auth_rate_limit(request(), 'login:failed', 'one@example.test')
    with pytest.raises(HTTPException) as error:
        main._password_auth_rate_limit(request(), 'login', 'one@example.test')
    assert error.value.status_code == 429
    assert error.value.detail['retry_after'] > 0
    assert error.value.headers['Retry-After'] == str(error.value.detail['retry_after'])
    main._password_auth_rate_limit(request('203.0.113.10'), 'login', 'two@example.test')

def test_reset_request_counts_each_call():
    main._password_auth_events.clear()
    for _ in range(8):
        main._password_auth_rate_limit(request(), 'reset_request', 'one@example.test')
    with pytest.raises(HTTPException):
        main._password_auth_rate_limit(request(), 'reset_request', 'one@example.test')
