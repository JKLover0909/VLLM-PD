import pytest, requests
from domain.abnormal.readonly import ABNORMAL_READ_PATHS, abnormal_allow, readonly_abnormal_client


def test_abnormal_allow_rules():
    assert ABNORMAL_READ_PATHS
    assert abnormal_allow("POST", "/mes/handleAbnormal/handleAbnormal/getProcess") is True
    assert abnormal_allow("POST", "/api/file-common/upload") is False
    assert abnormal_allow("GET", "/core/dynamics") is False
    # sign-in is handled by the session itself, never by allow
    assert abnormal_allow("POST", "/user/signin") is False


def test_abnormal_upload_sends_nothing_and_returns_fallback():
    c = readonly_abnormal_client("svc", "pw"); c.token = "t"
    sent = []

    def tr(request, **kw):
        sent.append((request.method, request.url, dict(request.headers)))
        r = requests.Response(); r.status_code = 200
        return r

    c.s._transport = tr
    # AbnormalClient.upload swallows every exception, so the proof is the fallback URL.
    url = c.upload("a.pdf", b"x")
    assert sent == []
    assert url.startswith("/agent/uploads/")


def test_abnormal_client_tag_header_on_allowed_post():
    c = readonly_abnormal_client("svc", "pw"); c.token = "t"
    sent = []

    def tr(request, **kw):
        sent.append((request.method, request.url, dict(request.headers)))
        r = requests.Response(); r.status_code = 200
        r._content = b'{"data": []}'; r.headers["content-type"] = "application/json"
        return r

    c.s._transport = tr
    assert c.get_processes() == []
    assert sent[0][2]["X-Client-Tag"] == "svc-read"
