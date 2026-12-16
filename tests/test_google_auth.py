"""Offline Google Identity login tests; Google token verification is stubbed."""
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.google_auth import create_google_auth_router


class FakeDirectory:
    def __init__(self):
        self.by_email = {"known@meiko.vn": "123456"}
        self.by_id = {"123456": {"id": "123456", "name": "Known", "company_email": "known@meiko.vn"},
                      "654321": {"id": "654321", "name": "New", "company_email": ""}}

    def lookup_by_email(self, email):
        ident = self.by_email.get(email.casefold())
        return self.lookup(ident) if ident else None

    def lookup(self, employee_id):
        record = self.by_id.get(employee_id)
        return dict(record) if record else None

    def profile(self, employee_id):
        record = self.lookup(employee_id)
        if record:
            record.update(department_size=1, department_heads=[], department_deputies=[])
        return record


def _client(tmp_path, claims=None):
    app = FastAPI()
    directory = FakeDirectory()
    tokens = {"signed-id-token-known-valid": {
        "iss": "https://accounts.google.com", "aud": "test-client.apps.googleusercontent.com",
        "sub": "google-sub-known", "email": "known@meiko.vn", "email_verified": True,
        "hd": "meiko.vn", "nonce": "nonce-1",
    }, "signed-id-token-new-valid": {
        "iss": "https://accounts.google.com", "aud": "test-client.apps.googleusercontent.com",
        "sub": "google-sub-new", "email": "new@meiko.vn", "email_verified": True,
        "hd": "meiko.vn", "nonce": "nonce-1",
    }}
    tokens.update(claims or {})

    app.state.test_nonce = ""

    def verify(token, audience):
        assert audience == "test-client.apps.googleusercontent.com"
        if token not in tokens:
            raise ValueError("invalid token")
        claims = dict(tokens[token])
        claims["nonce"] = "different-nonce" if token.endswith("wrong-nonce") else app.state.test_nonce
        if token.endswith("wrong-audience"):
            claims["aud"] = "evil"
        return claims

    router = create_google_auth_router(
        db_path=tmp_path / "accounts.sqlite", client_id="test-client.apps.googleusercontent.com",
        allowed_domain="meiko.vn", session_ttl_hours=1, directory=directory,
        verify_token=verify,
    )
    router.google_auth_store.lookup_profile = directory.profile
    app.include_router(router)
    return TestClient(app), directory


def _csrf(client):
    response = client.get("/auth/google/config")
    assert response.status_code == 200 and response.json()["enabled"] is True
    client.app.state.test_nonce = response.json()["nonce"]
    return response.json(), client.cookies.get("meibook_google_csrf")


def _login(client, token="signed-id-token-known-valid", nonce=None, csrf=None):
    csrf = csrf if csrf is not None else client.cookies.get("meibook_google_csrf")
    nonce = nonce if nonce is not None else client.app.state.test_nonce
    return client.post("/auth/google", json={"credential": token, "nonce": nonce, "g_csrf_token": csrf})


def test_config_only_exposes_public_client_id_and_sets_csrf_and_nonce_cookies(tmp_path):
    client, _ = _client(tmp_path)
    response = client.get("/auth/google/config")
    assert response.json() == {"enabled": True, "client_id": "test-client.apps.googleusercontent.com", "nonce": response.json()["nonce"]}
    assert response.json()["nonce"]
    assert client.cookies.get("meibook_google_csrf")
    assert client.cookies.get("meibook_google_nonce") == response.json()["nonce"]
    assert "HttpOnly" not in response.headers["set-cookie"].split("meibook_google_csrf=")[1].split(";")[0]


def test_domain_and_verified_workspace_claims_are_required(tmp_path):
    client, _ = _client(tmp_path, {
        "signed-id-token-wrong-domain": {"iss": "https://accounts.google.com", "aud": "test-client.apps.googleusercontent.com", "sub": "s1", "email": "x@meiko.vn.attacker.example", "email_verified": True, "hd": "meiko.vn.attacker.example", "nonce": "nonce-1"},
        "signed-id-token-unhosted": {"iss": "https://accounts.google.com", "aud": "test-client.apps.googleusercontent.com", "sub": "s2", "email": "x@meiko.vn", "email_verified": True, "nonce": "nonce-1"},
        "signed-id-token-unverified": {"iss": "https://accounts.google.com", "aud": "test-client.apps.googleusercontent.com", "sub": "s3", "email": "x@meiko.vn", "email_verified": False, "hd": "meiko.vn", "nonce": "nonce-1"},
        "signed-id-token-wrong-issuer": {"iss": "https://evil.example", "aud": "test-client.apps.googleusercontent.com", "sub": "s4", "email": "x@meiko.vn", "email_verified": True, "hd": "meiko.vn", "nonce": "nonce-1"},
        "signed-id-token-wrong-audience": {"iss": "https://accounts.google.com", "aud": "evil", "sub": "s5", "email": "x@meiko.vn", "email_verified": True, "hd": "meiko.vn", "nonce": "nonce-1"},
    })
    _csrf(client)
    for token in ("signed-id-token-wrong-domain", "signed-id-token-unhosted", "signed-id-token-unverified", "signed-id-token-wrong-issuer", "signed-id-token-wrong-audience"):
        assert _login(client, token).status_code == 403
    assert _login(client, "invalid").status_code == 401


def test_csrf_and_nonce_mismatch_fail_without_creating_session(tmp_path):
    client, _ = _client(tmp_path)
    _, csrf = _csrf(client)
    assert client.post("/auth/google", json={"credential": "signed-id-token-known-valid", "nonce": "nonce-1", "g_csrf_token": "wrong"}).status_code == 403
    assert client.post("/auth/google", json={"credential": "signed-id-token-known-valid", "nonce": "wrong", "g_csrf_token": csrf}).status_code == 403
    assert client.get("/auth/google/me").status_code == 401


def test_signed_token_nonce_must_match_request_and_cookie(tmp_path):
    client, _ = _client(tmp_path, {"signed-id-token-wrong-nonce": {
        "iss": "https://accounts.google.com", "aud": "test-client.apps.googleusercontent.com",
        "sub": "sub", "email": "known@meiko.vn", "email_verified": True, "hd": "meiko.vn",
    }})
    _csrf(client)
    assert _login(client, "signed-id-token-wrong-nonce").status_code == 403
    assert client.get("/auth/google/me").status_code == 401


def test_existing_directory_email_authenticates_without_entering_employee_code(tmp_path):
    client, _ = _client(tmp_path)
    _csrf(client)
    response = _login(client)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "authenticated"
    assert body["employee"]["id"] == "123456"
    assert client.cookies.get("meibook_session")
    me = client.get("/auth/google/me")
    assert me.status_code == 200 and me.json()["employee"]["company_email"] == "known@meiko.vn"
    cookie = response.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie
    assert "token" not in response.text.lower()


def test_new_workspace_email_requires_employee_id_then_creates_authenticated_session(tmp_path):
    client, _ = _client(tmp_path)
    _csrf(client)
    first = _login(client, "signed-id-token-new-valid")
    assert first.status_code == 200 and first.json() == {"status": "employee_id_required"}
    assert client.get("/auth/google/me").status_code == 401
    assert client.post("/auth/google/employee-id", json={"employee_id": "000000"}, headers={"X-CSRF-Token": client.cookies["meibook_google_csrf"]}).status_code == 403
    assert client.post("/auth/google/employee-id", json={"employee_id": "999999"}, headers={"X-CSRF-Token": client.cookies["meibook_google_csrf"]}).status_code == 403
    done = client.post("/auth/google/employee-id", json={"employee_id": "654321"}, headers={"X-CSRF-Token": client.cookies["meibook_google_csrf"]})
    assert done.status_code == 200 and done.json()["status"] == "authenticated"
    assert done.json()["employee"]["id"] == "654321"
    assert client.get("/auth/google/me").status_code == 200


def test_employee_mapping_is_unique_and_google_sub_binding_is_stable(tmp_path):
    client, _ = _client(tmp_path, {
        "signed-id-token-other": {"iss": "https://accounts.google.com", "aud": "test-client.apps.googleusercontent.com", "sub": "google-sub-other", "email": "other@meiko.vn", "email_verified": True, "hd": "meiko.vn", "nonce": "nonce-1"},
    })
    _csrf(client)
    assert _login(client, "signed-id-token-new-valid").json()["status"] == "employee_id_required"
    first = client.post("/auth/google/employee-id", json={"employee_id": "654321"}, headers={"X-CSRF-Token": client.cookies["meibook_google_csrf"]})
    assert first.status_code == 200
    client.post("/auth/google/logout", headers={"X-CSRF-Token": client.cookies["meibook_google_csrf"]})
    _csrf(client)
    assert _login(client, "signed-id-token-other").json()["status"] == "employee_id_required"
    collision = client.post("/auth/google/employee-id", json={"employee_id": "654321"}, headers={"X-CSRF-Token": client.cookies["meibook_google_csrf"]})
    assert collision.status_code == 409


def test_logout_revokes_cookie_session_and_cookie_is_http_only(tmp_path):
    client, _ = _client(tmp_path)
    _csrf(client)
    assert _login(client).status_code == 200
    assert client.get("/auth/google/me").status_code == 200
    logout = client.post("/auth/google/logout", headers={"X-CSRF-Token": client.cookies["meibook_google_csrf"]})
    assert logout.status_code == 204
    assert client.get("/auth/google/me").status_code == 401


def test_google_auth_disabled_fails_closed(tmp_path):
    app = FastAPI()
    app.include_router(create_google_auth_router(
        db_path=tmp_path / "accounts.sqlite", client_id="", allowed_domain="meiko.vn",
        session_ttl_hours=1, directory=FakeDirectory(), verify_token=lambda *_: {},
    ))
    client = TestClient(app)
    assert client.get("/auth/google/config").json() == {"enabled": False, "client_id": ""}
    assert client.post("/auth/google", json={}).status_code == 503
