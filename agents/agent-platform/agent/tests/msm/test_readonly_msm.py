import pytest, requests
from agent_core.readonly_session import ReadOnlyViolation
from domain.msm.client import MsmAuthError
from domain.msm.readonly import readonly_msm_client, msm_allow, MSM_READ_API_IDS

def _fake(c, sent, body=None):
    def tr(request, **kw):
        sent.append((request.method, request.url, dict(request.headers)))
        r = requests.Response(); r.status_code = 200
        r._content = (body or b'{"data": [], "pagination": null}'); r.headers["content-type"] = "application/json"
        return r
    c.s._transport = tr

def test_allow_rules():
    assert msm_allow("GET", "/api/dynamic/MSM_MACHINE_GET_001/get")
    assert not msm_allow("GET", "/api/dynamic/MSM_MACHINE_GET_001/update")
    assert not msm_allow("PUT", "/api/dynamic/MSM_MACHINE_GET_001/update")
    assert not msm_allow("GET", "/api/dynamic/SOME_WRITE_API/get")
    assert "MSM_MACHINE_GET_001" in MSM_READ_API_IDS

def test_msm_write_methods_and_upload_refused_for_msm_client():
    c = readonly_msm_client("svc", "pw"); c.token = "t"
    sent = []; _fake(c, sent)
    for call in (lambda: c.write("MSM_MACHINE_UPDATE_001", {"a": 1}, "update"),
                 lambda: c.write("MSM_MACHINE_UPDATE_001", {"a": 1}, "delete"),
                 lambda: c.write("MSM_MACHINE_ADD_001", {"a": 1}, "insert"),
                 lambda: c.upload("a.pdf", b"x"),
                 lambda: c.get("MSM_USER_DELETE_001")):
        with pytest.raises(ReadOnlyViolation):
            call()
    assert sent == []

def test_client_tag_header_on_allowed_get():
    c = readonly_msm_client("svc", "pw"); c.token = "t"
    sent = []; _fake(c, sent)
    c.get("MSM_MACHINE_GET_001")
    assert sent[0][2]["X-Client-Tag"] == "svc-read"

def test_signin_cap_becomes_msm_auth_error(monkeypatch):
    monkeypatch.setenv("SERVICE_SIGNIN_CAP", "1")
    c = readonly_msm_client("svc", "pw")
    sent = []
    def tr(request, **kw):
        sent.append(request.url)
        r = requests.Response(); r.status_code = 401; r._content = b"no"; return r
    c.s._transport = tr
    from domain.msm.client import MsmApiError
    with pytest.raises(MsmApiError):
        c.signin()                      # first sign-in goes out, site answers 401
    with pytest.raises(MsmAuthError):
        c.signin()                      # cap reached: auth error, no second request
    assert len(sent) == 1
