import pytest
from fastapi import HTTPException

from src.api.principal import (
    require_matching_principal, reset_principal, set_principal,
)


def test_disabled_enforcement_keeps_legacy_behaviour():
    require_matching_principal("123456", False)


def test_enforced_requires_matching_session_principal():
    with pytest.raises(HTTPException) as missing:
        require_matching_principal("123456", True)
    assert missing.value.status_code == 401
    token = set_principal("123456")
    try:
        require_matching_principal("123456", True)
        with pytest.raises(HTTPException) as other:
            require_matching_principal("654321", True)
        assert other.value.status_code == 403
    finally:
        reset_principal(token)


def test_guest_is_allowed_without_session_but_not_spoofable_as_employee():
    require_matching_principal("000000", True)
    with pytest.raises(HTTPException):
        require_matching_principal("", True)
