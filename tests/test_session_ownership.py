import pytest

from src.api.principal import reset_principal, scoped_session_key, set_principal
from src.api.session_ownership import SessionOwnerStore

S1 = "11111111-1111-4111-8111-111111111111"
S2 = "22222222-2222-4222-8222-222222222222"


def test_first_touch_claims_and_other_owner_is_refused(tmp_path):
    store = SessionOwnerStore(tmp_path / "o.sqlite")
    assert store.authorize(S1, "123456") is True
    assert store.authorize(S1, "123456") is True
    assert store.authorize(S1, "654321") is False
    assert store.authorize(S1, "guest") is False
    assert store.authorize(S2, "guest") is True
    assert store.authorize(S2, "123456") is False


def test_ownership_survives_restart_and_release_requires_owner(tmp_path):
    path = tmp_path / "o.sqlite"
    SessionOwnerStore(path).authorize(S1, "123456")
    store = SessionOwnerStore(path)
    assert store.authorize(S1, "654321") is False
    assert store.release(S1, "654321") is False
    assert store.release(S1, "123456") is True
    assert store.authorize(S1, "654321") is True


def test_invalid_input_is_refused(tmp_path):
    store = SessionOwnerStore(tmp_path / "o.sqlite")
    assert store.authorize("", "123456") is False
    assert store.authorize(S1, "") is False
    with pytest.raises(ValueError):
        SessionOwnerStore(":memory:")


def test_scoped_session_key_separates_principals_and_guests():
    assert scoped_session_key(S1) == f"guest\0{S1}"
    token = set_principal("123456")
    try:
        assert scoped_session_key(S1) == f"123456\0{S1}"
    finally:
        reset_principal(token)


def test_main_authorize_session_enforces_owner_and_is_inert_when_disabled(
    tmp_path, monkeypatch
):
    from fastapi import HTTPException

    from src.api import main

    store = SessionOwnerStore(tmp_path / "o.sqlite")
    monkeypatch.setattr(main, "session_owner_store", store)

    monkeypatch.setattr(main, "EMPLOYEE_AUTH_ENFORCED", False)
    other = set_principal("654321")
    try:
        main.authorize_session(S1)  # no-op, nothing claimed
    finally:
        reset_principal(other)
    assert store.authorize(S1, "123456") is True

    monkeypatch.setattr(main, "EMPLOYEE_AUTH_ENFORCED", True)
    other = set_principal("654321")
    try:
        with pytest.raises(HTTPException) as refused:
            main.authorize_session(S1)
        assert refused.value.status_code == 403
        assert refused.value.detail["code"] == "SESSION_NOT_OWNED"
    finally:
        reset_principal(other)
    owner = set_principal("123456")
    try:
        main.authorize_session(S1)
    finally:
        reset_principal(owner)
    with pytest.raises(HTTPException):  # guest cannot reach an employee's session
        main.authorize_session(S1)


@pytest.mark.parametrize("module,cls", [
    ("msm_agent", "MsmSessions"),
    ("fivem1e_agent", "Fivem1eSessions"),
    ("abnormal_agent", "AbnormalSessions"),
])
def test_agent_threads_are_not_shared_between_owners(module, cls):
    import importlib

    sessions = getattr(importlib.import_module(f"src.api.{module}"), cls)()
    mine = set_principal("123456")
    try:
        sessions.bind(S1, "thread-a")
        assert sessions.thread(S1) == "thread-a"
    finally:
        reset_principal(mine)
    other = set_principal("654321")
    try:
        assert sessions.thread(S1) is None
    finally:
        reset_principal(other)
    assert sessions.thread(S1) is None  # guest bucket is separate too
