import json
import logging

import pytest

from domain.fivem1e.client import Fivem1eApiError, Fivem1eAuthError, Fivem1eClient
from fivem1e_fakes import FakeReadSession, FakeSession, REPORTS


class Clock:
    def __init__(self):
        self.value = 0.0

    def __call__(self) -> float:
        return self.value


def make_client(session, **kwargs):
    return Fivem1eClient(
        username="u",
        password="p",
        api_url="http://5m1e.test",
        session=session,
        page_size=kwargs.pop("page_size", 2),
        cache_ttl_s=kwargs.pop("cache_ttl_s", 60),
        max_pages=kwargs.pop("max_pages", 20),
        clock=kwargs.pop("clock", Clock()),
        **kwargs,
    )


def test_signin_sets_token_and_header_and_forgets_password():
    session = FakeSession([])
    client = make_client(session)
    client.signin()
    assert client.token == "tok-test"
    assert client.password is None
    assert session.headers["Authorization"] == "Bearer tok-test"


def test_load_reports_uses_fixed_body_and_paginates():
    session = FakeSession(REPORTS)
    client = make_client(session)

    rows, truncated = client.load_reports()

    assert len(rows) == 4
    assert truncated is False
    assert session.signin_calls == 1
    assert session.data_calls == 3
    first, second, third = session.data_bodies
    assert first["Where"] == "1=1"
    assert first["Order"] == "Id"
    assert first["Direction"] == "ASC"
    assert first["Action_Name"] == "main"
    assert first["Is_HQ"] is False
    assert first["filterByObject"] is None
    assert first["Offset"] == 0
    assert first["Limit"] == 2
    assert second["Offset"] == 2
    assert third["Offset"] == 4


def test_load_reports_raises_auth_error_on_expired_token():
    session = FakeSession(REPORTS, unauthorized_once=True)
    client = make_client(session)

    with pytest.raises(Fivem1eAuthError):
        client.load_reports()

    assert session.signin_calls == 1
    assert session.data_calls == 1


def test_load_reports_never_relogins_without_password():
    session = FakeSession(REPORTS, always_unauthorized=True)
    client = make_client(session)

    with pytest.raises(Fivem1eAuthError):
        client.load_reports()

    assert session.signin_calls == 1
    assert session.data_calls == 1


def test_cache_avoids_second_fetch_within_ttl():
    clock = Clock()
    session = FakeSession(REPORTS)
    client = make_client(session, clock=clock)

    client.load_reports()
    client.load_reports()
    assert session.data_calls == 3

    clock.value = 61
    client.load_reports()
    assert session.data_calls == 6


def test_truncation_is_reported_when_page_cap_is_hit():
    session = FakeSession(REPORTS)
    client = make_client(session, max_pages=2)

    rows, truncated = client.load_reports()

    assert len(rows) == 4
    assert truncated is True
    assert session.data_calls == 2


def test_api_error_raises():
    session = FakeSession(REPORTS, api_status=500)
    client = make_client(session)

    with pytest.raises(Fivem1eApiError):
        client.load_reports()


SIGNIN_USER = {
    "userId": 12,
    "fullName": "Nguyễn Văn A",
    "divisionId": "FE",
    "divisionName": "Kiểm tra thiết bị",
    "email": "user.a@meibook.vn",
    "phoneNumber": "0901234567",
}

PROFILE_ROWS = [{
    "User_Name": "viewer",
    "Full_Name": "Trần Thị B",
    "Division_Id": "MA",
    "Email": "tran.b@meibook.vn",
    "User_Level": 9,
    "Email_Address": "tran.b.ext@partner.vn",
}]


def test_profile_keeps_only_name_and_division():
    session = FakeSession([], user=SIGNIN_USER)
    client = make_client(session)

    client.signin()

    assert client.profile == {"fullName": "Nguyễn Văn A", "divisionName": "Kiểm tra thiết bị"}
    blob = json.dumps(client.profile, ensure_ascii=False)
    for secret in (SIGNIN_USER["email"], SIGNIN_USER["phoneNumber"], str(SIGNIN_USER["userId"]),
                   SIGNIN_USER["divisionId"]):
        assert secret not in blob, secret


def test_profile_not_in_repr_or_logs(caplog):
    session = FakeSession([], user=SIGNIN_USER)
    client = make_client(session)
    client.signin()

    for text in (repr(client), str(client)):
        for secret in (SIGNIN_USER["email"], SIGNIN_USER["phoneNumber"],
                       SIGNIN_USER["divisionName"]):
            assert secret not in text, secret

    logger = logging.getLogger("domain.fivem1e.client")
    with caplog.at_level(logging.INFO, logger="domain.fivem1e.client"):
        logger.info("client %s / %r", client, client)
    assert SIGNIN_USER["email"] not in caplog.text
    assert SIGNIN_USER["phoneNumber"] not in caplog.text


def test_from_token_fetches_profile_and_keeps_only_allowed_fields():
    session = FakeReadSession(profile_rows=PROFILE_ROWS)
    client = Fivem1eClient.from_token(
        "a.b.c", username="viewer", api_url="http://5m1e.test", session=session,
    )

    profile = client.fetch_profile()

    assert profile == {"fullName": "Trần Thị B", "divisionName": "MA"}
    posts = [p for p in session.posts if p[0].endswith("/api/dynamics")]
    assert len(posts) == 1
    url, body = posts[0]
    assert url == "http://5m1e.test/api/dynamics"
    assert body["ServiceName"] == "mes_core_mkhc"
    assert body["ActionName"] == "COR_CP_00_EDIT"
    assert body["Condition"] == {"User_Name": "viewer", "schemaCore": "MES_CORE_MKHC"}
    blob = json.dumps(profile, ensure_ascii=False)
    for secret in ("tran.b@meibook.vn", "tran.b.ext@partner.vn", "9"):
        assert secret not in blob, secret
    # one extra read per session (design Q5): the second call is served from the cache
    assert client.fetch_profile() == profile
    assert len([p for p in session.posts if p[0].endswith("/api/dynamics")]) == 1


def test_fetch_profile_without_username_never_calls_dynamics():
    session = FakeReadSession(profile_rows=PROFILE_ROWS)
    client = Fivem1eClient(api_url="http://5m1e.test", session=session, token="tok")

    assert client.fetch_profile() is None
    assert not [p for p in session.posts if p[0].endswith("/api/dynamics")]


def test_fetch_profile_without_division_rows_stays_soft():
    session = FakeReadSession(profile_rows=[])
    client = Fivem1eClient.from_token(
        "a.b.c", username="viewer", api_url="http://5m1e.test", session=session,
    )

    assert client.fetch_profile() is None
    assert client.profile == {}
