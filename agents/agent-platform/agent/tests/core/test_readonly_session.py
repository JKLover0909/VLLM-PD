import pytest
import requests
from agent_core.readonly_session import ReadOnlySession, ReadOnlyViolation, SigninCapExceeded

class Rec(ReadOnlySession):
    def _transport(self, request, **kw):
        self.sent.append((request.method, request.url, dict(request.headers)))
        r = requests.Response(); r.status_code = 200
        return r

def mk(max_signins=3, clock=None):
    kw = {"clock": clock} if clock else {}
    s = Rec(allow=lambda m, p: m == "GET" and p.startswith("/api/dynamic/OK_"),
            signin_url="http://x/user/signin", client_tag="svc-read", max_signins=max_signins, **kw)
    s.sent = []
    return s

def test_get_allowlisted_sends_with_tag():
    s = mk(); s.get("http://x/api/dynamic/OK_1/get")
    assert s.sent[0][0] == "GET" and s.sent[0][2]["X-Client-Tag"] == "svc-read"

@pytest.mark.parametrize("method", ["PUT", "DELETE", "PATCH", "put"])
def test_non_get_refused_no_request(method):
    s = mk()
    with pytest.raises(ReadOnlyViolation):
        s.request(method, "http://x/api/dynamic/OK_1/update")
    assert s.sent == []

def test_post_to_non_allowlisted_path_refused_no_request():
    s = mk()
    with pytest.raises(ReadOnlyViolation):
        s.post("http://x/api/file-common/upload", files={"files": ("a", b"x")})
    assert s.sent == []

def test_get_non_allowlisted_refused():
    s = mk()
    with pytest.raises(ReadOnlyViolation):
        s.get("http://x/api/dynamic/BAD_1/get")
    assert s.sent == []

def test_prepared_request_send_is_gated():
    s = mk()
    with pytest.raises(ReadOnlyViolation):
        s.send(requests.Request("DELETE", "http://x/api/dynamic/OK_1/delete").prepare())
    assert s.sent == []

def test_redirect_to_non_allowlisted_url_refused():
    # Uses a fake adapter so the REAL Session.send and its redirect loop run;
    # replacing _transport would bypass redirect handling.
    from requests.adapters import BaseAdapter
    seen = []
    class Redirecting(BaseAdapter):
        def send(self, request, **kw):
            seen.append(request.url)
            r = requests.Response(); r.status_code = 302; r.url = request.url
            r.headers["Location"] = "http://x/api/dynamic/BAD_1/get"
            r.request = request; r._content = b""
            r.raw = __import__("io").BytesIO(b"")
            return r
        def close(self): pass
    s = ReadOnlySession(allow=lambda m, p: m == "GET" and p.startswith("/api/dynamic/OK_"),
                        signin_url="http://x/user/signin", client_tag="svc-read")
    s.mount("http://", Redirecting())
    with pytest.raises(ReadOnlyViolation):
        s.get("http://x/api/dynamic/OK_1/get")
    assert seen == ["http://x/api/dynamic/OK_1/get"]

def test_signin_post_allowed_exactly_and_other_signin_path_refused():
    s = mk(); s.post("http://x/user/signin", json={})
    assert len(s.sent) == 1
    with pytest.raises(ReadOnlyViolation):
        s.post("http://x/user/signin/other", json={})

def test_signin_cap_raises_after_three_in_window():
    s = mk()
    for _ in range(3):
        s.post("http://x/user/signin", json={})
    with pytest.raises(SigninCapExceeded):
        s.post("http://x/user/signin", json={})
    assert len(s.sent) == 3

def test_signin_cap_window_expires():
    now = [0.0]
    s = mk(clock=lambda: now[0])
    for _ in range(3):
        s.post("http://x/user/signin", json={})
    now[0] = 601.0
    s.post("http://x/user/signin", json={})
    assert len(s.sent) == 4
