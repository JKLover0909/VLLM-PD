"""Synthetic tests for staged employee password activation."""
import pytest

from src.auth.employee_password_store import EmployeePasswordStore


def test_activation_requires_initial_code_and_cannot_be_replayed(tmp_path):
    store = EmployeePasswordStore(tmp_path / "accounts.sqlite")
    assert not store.activate("person@example.test", "123456", "wrong", "a-long-password")
    assert store.activate("person@example.test", "123456", "123456", "a-long-password")
    assert store.verify("PERSON@example.test", "123456", "a-long-password")
    assert not store.verify("person@example.test", "123456", "123456")
    assert not store.activate("person@example.test", "123456", "123456", "another-long-password")
    assert not store.verify("person@example.test", "654321", "a-long-password")


def test_activation_rejects_short_password_and_guest(tmp_path):
    store = EmployeePasswordStore(tmp_path / "accounts.sqlite")
    with pytest.raises(ValueError):
        store.activate("person@example.test", "123456", "123456", "short")
    assert not store.activate("person@example.test", "000000", "000000", "a-long-password")


def test_provisioned_account_keeps_reminder_until_authenticated_change(tmp_path):
    store = EmployeePasswordStore(tmp_path / "accounts.sqlite")
    assert store.provision("person@example.test", "123456") is True
    assert store.provision("person@example.test", "123456") is False
    assert store.provision("guest@example.test", "000000") is False
    assert store.verify("person@example.test", "123456", "123456")
    assert store.must_change("person@example.test") is True
    # Wrong initial password cannot take over the account.
    with pytest.raises(ValueError):
        store.activate("person@example.test", "123456", "123456", "short")
    assert not store.activate("person@example.test", "123456", "654321", "a-long-password-1")
    assert not store.activate("person@example.test", "123456", "123456", "a-long-password-1")
    assert store.change("person@example.test", "123456", "123456", "a-long-password-1", on_change=lambda _: True)
    assert store.must_change("person@example.test") is False
    assert not store.verify("person@example.test", "123456", "123456")
    assert store.verify("person@example.test", "123456", "a-long-password-1")
    # Once changed, the initial password can no longer activate again.
    assert not store.activate("person@example.test", "123456", "123456", "another-long-password")
