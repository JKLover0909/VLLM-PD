import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from src.api.employee_password_auth import create_employee_password_router
from src.auth.employee_password_reset import PasswordResetService
from src.auth.employee_password_store import EmployeePasswordStore


@pytest.fixture
def client(tmp_path):
    app = FastAPI()
    attempts = []

    def limit(request, action, email):
        attempts.append((action, email))
        if email == "blocked@example.test":
            raise HTTPException(429, "Rate limited")

    app.include_router(create_employee_password_router(
        EmployeePasswordStore(tmp_path / "passwords.sqlite"),
        lookup_employee_id=lambda email: "123456" if email == "person@example.test" else None,
        rate_limit=limit,
        allowed_origin="https://example.test",
    ))
    with TestClient(app, base_url="https://example.test", headers={
        "origin": "https://example.test", "x-requested-with": "employee-password-auth"
    }) as test_client:
        test_client.attempts = attempts
        yield test_client


def activate(client, **overrides):
    payload = {"email": "Person@example.test", "password": "123456", "new_password": "a long new password"}
    payload.update(overrides)
    return client.post("/auth/password/activate", json=payload)


def login(client, **overrides):
    payload = {"email": "person@example.test", "password": "a long new password"}
    payload.update(overrides)
    return client.post("/auth/password/login", json=payload)


def test_activation_login_session_and_logout(client):
    assert activate(client).status_code == 200
    assert activate(client).status_code == 400
    assert login(client, password="123456").status_code == 401
    response = login(client)
    assert response.status_code == 200
    assert "Secure" in response.headers["set-cookie"]
    assert "HttpOnly" in response.headers["set-cookie"]
    assert "SameSite=strict" in response.headers["set-cookie"]
    csrf = response.json()["csrf_token"]
    assert client.get("/auth/password/session").json()["employee_id"] == "123456"
    assert client.post("/auth/password/logout").status_code == 403
    assert client.post("/auth/password/logout", headers={"x-csrf-token": csrf}).status_code == 204
    assert client.get("/auth/password/session").status_code == 401


def test_session_survives_router_recreation_and_directory_removal(tmp_path):
    db = tmp_path / "accounts.sqlite"
    allowed = {"person@example.test": "123456"}
    def build():
        app = FastAPI()
        app.include_router(create_employee_password_router(
            EmployeePasswordStore(db), lookup_employee_id=allowed.get,
            rate_limit=lambda *args: None, allowed_origin="https://example.test",
        ))
        return TestClient(app, base_url="https://example.test", headers={
            "origin": "https://example.test", "x-requested-with": "employee-password-auth",
        })
    with build() as first:
        assert activate(first).status_code == 200
        response = login(first)
        assert response.status_code == 200
        cookie = first.cookies.get("__Host-employee_session")
    with build() as second:
        second.cookies.set("__Host-employee_session", cookie)
        restored = second.post("/auth/password/session")
        assert restored.status_code == 200
        csrf = restored.json()["csrf_token"]
        assert second.post("/auth/password/logout", headers={"x-csrf-token": csrf}).status_code == 204
        second.cookies.set("__Host-employee_session", cookie)
        assert second.get("/auth/password/session").status_code == 401
    with build() as third:
        assert login(third).status_code == 200
        allowed.clear()
        assert third.get("/auth/password/session").status_code == 401


def test_activation_requires_directory_and_initial_password(client):
    assert activate(client, email="other@example.test").status_code == 400
    assert activate(client, password="wrong").status_code == 400
    assert login(client).status_code == 401
    assert activate(client).status_code == 200


def test_localhost_http_is_supported_only_when_explicitly_enabled(tmp_path):
    store = EmployeePasswordStore(tmp_path / "passwords.sqlite")
    options = dict(lookup_employee_id=lambda email: None, rate_limit=lambda *args: None)
    with pytest.raises(ValueError):
        create_employee_password_router(store, allowed_origin="http://localhost:8002", **options)
    router = create_employee_password_router(
        store, allowed_origin="http://localhost:8002", allow_insecure_localhost=True, **options
    )
    app = FastAPI()
    app.include_router(router)
    with TestClient(app, base_url="http://localhost:8002") as test_client:
        assert test_client.get("/auth/password/session").status_code == 401
    with pytest.raises(ValueError):
        create_employee_password_router(
            store, allowed_origin="http://example.test", allow_insecure_localhost=True, **options
        )


def test_csrf_and_rate_limit(client):
    assert activate(client, headers="invalid").status_code == 422
    response = client.post("/auth/password/activate", json={}, headers={"origin": "https://evil.test"})
    assert response.status_code in (403, 422)
    assert login(client, email="blocked@example.test").status_code == 429
    assert ("login", "blocked@example.test") in client.attempts
    assert client.post("/auth/password/login", json={"email": "person@example.test", "password": "anything"}, headers={"origin": "https://evil.test"}).status_code == 403
    assert client.get("/auth/password/session").status_code == 401


def test_login_and_session_include_profile_when_configured(tmp_path):
    app = FastAPI()
    app.include_router(create_employee_password_router(
        EmployeePasswordStore(tmp_path / "p.sqlite"),
        lookup_employee_id=lambda email: "123456",
        rate_limit=lambda *args: None,
        allowed_origin="https://example.test",
        profile=lambda employee_id: {"id": employee_id, "name": "Synthetic"},
    ))
    with TestClient(app, base_url="https://example.test", headers={
        "origin": "https://example.test",
        "x-requested-with": "employee-password-auth",
    }) as c:
        assert activate(c).status_code == 200
        body = login(c).json()
        assert body["employee"] == {"id": "123456", "name": "Synthetic"}
        assert c.get("/auth/password/session").json()["employee"]["id"] == "123456"


def test_lan_https_multi_origin_and_password_reset_flow(tmp_path):
    sent = []
    store = EmployeePasswordStore(tmp_path / "p.sqlite")
    reset = PasswordResetService(
        store.db_path, b"synthetic-reset-key-32-bytes-ok!!",
        lambda recipient, code: sent.append((recipient, code)),
    )
    app = FastAPI()
    app.include_router(create_employee_password_router(
        store,
        lookup_employee_id=lambda email: "123456" if email == "person@example.test" else None,
        rate_limit=lambda *args: None,
        allowed_origin="http://localhost:8002, https://192.168.10.20:8443",
        allow_insecure_localhost=True,
        verified_reset_recipient=lambda email: email == "person@example.test",
        reset_service=reset,
    ))
    headers = {"origin": "https://192.168.10.20:8443", "x-requested-with": "employee-password-auth"}
    with TestClient(app, base_url="https://192.168.10.20:8443", headers=headers) as c:
        assert activate(c).status_code == 200
        first_login = login(c)
        assert first_login.status_code == 200
        assert "Secure" in first_login.headers["set-cookie"]
        assert c.get("/auth/password/session").status_code == 200

        # Unknown email returns generic 200 without sending mail
        assert c.post("/auth/password/reset/request", json={"email": "unknown@example.test"}).status_code == 200
        assert sent == []

        # Known email sends 6-digit code
        assert c.post("/auth/password/reset/request", json={"email": "Person@example.test"}).status_code == 200
        assert len(sent) == 1 and sent[0][0] == "person@example.test"
        code = sent[0][1]

        # Wrong code fails
        assert c.post("/auth/password/reset/confirm", json={
            "email": "person@example.test", "code": "000000" if code != "000000" else "111111",
            "new_password": "new-long-password-2",
        }).status_code == 400

        # Valid code updates password, revokes old session, and cannot be replayed
        assert c.post("/auth/password/reset/confirm", json={
            "email": "person@example.test", "code": code,
            "new_password": "new-long-password-2",
        }).status_code == 200
        assert c.get("/auth/password/session").status_code == 200
        assert c.post("/auth/password/reset/confirm", json={
            "email": "person@example.test", "code": code,
            "new_password": "new-long-password-3",
        }).status_code == 400
        assert login(c, password="a long new password").status_code == 401
        assert login(c, password="new-long-password-2").status_code == 200


def test_password_reset_is_refused_from_plain_http_origin(tmp_path):
    sent = []
    store = EmployeePasswordStore(tmp_path / "p.sqlite")
    reset = PasswordResetService(
        store.db_path, b"synthetic-reset-key-32-bytes-ok!!",
        lambda recipient, code: sent.append((recipient, code)),
    )
    app = FastAPI()
    app.include_router(create_employee_password_router(
        store,
        lookup_employee_id=lambda email: "123456",
        rate_limit=lambda *args: None,
        allowed_origin="http://localhost:8002",
        allow_insecure_localhost=True,
        reset_service=reset,
        verified_reset_recipient=lambda email: True,
    ))
    headers = {"origin": "http://localhost:8002", "x-requested-with": "employee-password-auth"}
    with TestClient(app, base_url="http://localhost:8002", headers=headers) as c:
        assert c.post("/auth/password/reset/request", json={"email": "person@example.test"}).status_code == 403
        assert c.post("/auth/password/reset/confirm", json={
            "email": "person@example.test", "code": "123456", "new_password": "a-long-password-9",
        }).status_code == 403
        assert sent == []


def test_explicit_http_lan_mode_allows_login_and_reset_but_defaults_stay_strict(tmp_path):
    sent = []
    store = EmployeePasswordStore(tmp_path / "p.sqlite")
    reset = PasswordResetService(
        store.db_path, b"synthetic-reset-key-32-bytes-ok!!",
        lambda recipient, code: sent.append((recipient, code)),
    )
    options = dict(
        lookup_employee_id=lambda email: "123456" if email == "person@example.test" else None,
        rate_limit=lambda *args: None,
        allowed_origin="http://192.168.10.20:8002",
        reset_service=reset,
        verified_reset_recipient=lambda email: True,
    )
    with pytest.raises(ValueError):
        create_employee_password_router(store, **options)

    app = FastAPI()
    app.include_router(create_employee_password_router(store, allow_insecure_http=True, **options))
    headers = {"origin": "http://192.168.10.20:8002", "x-requested-with": "employee-password-auth"}
    with TestClient(app, base_url="http://192.168.10.20:8002", headers=headers) as c:
        assert c.get("/auth/password/config").json() == {
            "enabled": True, "reset_enabled": True, "insecure_http_allowed": True,
            "reset_ttl": 600, "reset_cooldown": 60,
        }
        assert activate(c).status_code == 200
        response = login(c)
        assert response.status_code == 200
        assert "Secure" not in response.headers["set-cookie"]
        assert c.get("/auth/password/session").status_code == 200
        assert c.post("/auth/password/reset/request", json={"email": "person@example.test"}).status_code == 200
        assert len(sent) == 1
        assert c.post("/auth/password/reset/confirm", json={
            "email": "person@example.test", "code": sent[0][1], "new_password": "new-long-password-5",
        }).status_code == 200
        assert c.get("/auth/password/session").status_code == 200
        assert login(c, password="new-long-password-5").status_code == 200


def test_provisioned_login_demands_password_change_without_a_session(tmp_path):
    store = EmployeePasswordStore(tmp_path / "p.sqlite")
    assert store.provision("person@example.test", "123456")
    app = FastAPI()
    app.include_router(create_employee_password_router(
        store,
        lookup_employee_id=lambda email: "123456" if email == "person@example.test" else None,
        rate_limit=lambda *args: None,
        allowed_origin="https://example.test",
    ))
    headers = {"origin": "https://example.test", "x-requested-with": "employee-password-auth"}
    with TestClient(app, base_url="https://example.test", headers=headers) as c:
        denied = login(c, password="123456")
        assert denied.status_code == 403
        assert denied.json()["detail"]["code"] == "PASSWORD_CHANGE_REQUIRED"
        assert "set-cookie" not in denied.headers
        assert c.get("/auth/password/session").status_code == 401
        assert login(c, password="wrong-password-1").status_code == 401
        assert activate(c).status_code == 200
        assert login(c).status_code == 200


def test_http_test_mode_accepts_same_host_origin_only(tmp_path):
    store = EmployeePasswordStore(tmp_path / "p.sqlite")
    router = create_employee_password_router(
        store,
        lookup_employee_id=lambda email: "123456" if email == "person@example.test" else None,
        rate_limit=lambda *args: None,
        allowed_origin="http://localhost:8002",
        allow_insecure_http=True,
    )
    app = FastAPI()
    app.include_router(router)
    body = {"email": "person@example.test", "password": "x"}
    base = {"x-requested-with": "employee-password-auth"}
    with TestClient(app, base_url="http://100.64.0.9:8002") as c:
        same = c.post("/auth/password/login", json=body,
                      headers={**base, "origin": "http://100.64.0.9:8002"})
        assert same.status_code == 401  # origin accepted, credentials wrong
        cross = c.post("/auth/password/login", json=body,
                       headers={**base, "origin": "http://evil.test"})
        assert cross.status_code == 403
        https_downgrade = c.post("/auth/password/login", json=body,
                                 headers={**base, "origin": "https://100.64.0.9:8002"})
        assert https_downgrade.status_code == 403
    strict = FastAPI()
    strict.include_router(create_employee_password_router(
        store, lookup_employee_id=lambda e: None, rate_limit=lambda *a: None,
        allowed_origin="https://example.test",
    ))
    with TestClient(strict, base_url="http://100.64.0.9:8002") as c:
        assert c.post("/auth/password/login", json=body,
                      headers={**base, "origin": "http://100.64.0.9:8002"}).status_code == 403
