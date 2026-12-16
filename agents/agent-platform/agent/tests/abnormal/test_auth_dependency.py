"""Unit tests cho auth dependency (ISSUE-010)."""
from __future__ import annotations

import pytest
from fastapi import HTTPException
import deps
from domain.abnormal.client import AbnormalApiError


def test_client_for_token_missing_authorization():
    with pytest.raises(HTTPException) as exc_info:
        deps.client_for_token(None)
    assert exc_info.value.status_code == 401
    assert exc_info.value.headers == deps.HDR_401


def test_client_for_token_invalid_jwt():
    with pytest.raises(HTTPException) as exc_info:
        deps.client_for_token("Bearer invalid.token.payload")
    assert exc_info.value.status_code == 401
    assert exc_info.value.detail == deps.MSG_401_INVALID
    assert exc_info.value.headers == deps.HDR_401


def test_current_client_502_mapping(monkeypatch):
    def fake_client_for_token(auth):
        raise AbnormalApiError("Gateway timeout on MES")

    monkeypatch.setattr(deps, "client_for_token", fake_client_for_token)
    with pytest.raises(HTTPException) as exc_info:
        deps.current_client("Bearer test.token")
    assert exc_info.value.status_code == 502
    assert "Lỗi kiểm tra đăng nhập qua MES" in exc_info.value.detail
