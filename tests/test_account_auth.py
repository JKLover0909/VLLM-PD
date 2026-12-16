from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.account_auth import create_account_router


def _client(tmp_path):
    app = FastAPI()
    router = create_account_router(tmp_path / "accounts.sqlite")
    app.state.account_store = router.account_store
    app.include_router(router)
    return TestClient(app)


def _payload(**overrides):
    payload = {
        "email": "Employee@meiko.vn",
        "employee_id": "123456",
        "password": "Correct-Horse-42!",
        "password_confirm": "Correct-Horse-42!",
    }
    payload.update(overrides)
    return payload


def test_register_persists_company_email_and_password_hash_only(tmp_path):
    client = _client(tmp_path)

    response = client.post("/auth/register", json=_payload())

    assert response.status_code == 201
    assert response.json() == {
        "email": "employee@meiko.vn",
        "employee_id": "123456",
        "created": True,
    }
    row = client.app.state.account_store.get_by_email("employee@meiko.vn")
    assert row is not None
    assert row["password_hash"] != "Correct-Horse-42!"
    assert "password" not in row


def test_register_rejects_non_company_email(tmp_path):
    client = _client(tmp_path)

    response = client.post(
        "/auth/register",
        json=_payload(email="employee@meiko.vn.attacker.example"),
    )

    assert response.status_code == 422


def test_register_rejects_password_confirmation_mismatch(tmp_path):
    client = _client(tmp_path)

    response = client.post(
        "/auth/register", json=_payload(password_confirm="different-password")
    )

    assert response.status_code == 422


def test_register_rejects_duplicate_email_case_insensitively(tmp_path):
    client = _client(tmp_path)

    first = client.post("/auth/register", json=_payload())
    second = client.post(
        "/auth/register", json=_payload(email="EMPLOYEE@MEIKO.VN")
    )

    assert first.status_code == 201
    assert second.status_code == 409


def test_register_requires_employee_id_and_password_policy(tmp_path):
    client = _client(tmp_path)

    missing_employee = client.post(
        "/auth/register", json=_payload(employee_id=" ")
    )
    short_password = client.post(
        "/auth/register",
        json=_payload(
            email="second@meiko.vn",
            password="short",
            password_confirm="short",
        ),
    )

    assert missing_employee.status_code == 422
    assert short_password.status_code == 422
