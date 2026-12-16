"""MMS views client core (S1 Task 1): allow-lists, envelope, typed errors.

No network: FakeViewsSession from S0 fakes plus tiny local stubs.
"""
import json
import sys
from datetime import date, datetime
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[1]))  # agent/ -> import domain.mms
sys.path.insert(0, str(_HERE))  # tests/mms/ -> import fakes

from domain.mms import config as mms_config
from domain.mms.client import (
    MmsBadParams,
    MmsViewClient,
    MmsViewUnavailable,
)
from fakes import FakeResponse, FakeViewsSession

FIX = _HERE / "fixtures"


def _envelopes() -> dict:
    return json.loads((FIX / "envelopes.json").read_text(encoding="utf-8"))


@pytest.fixture
def fake():
    session = FakeViewsSession(envelopes=_envelopes())
    client = MmsViewClient(base_url="http://x", api_key="SECRET", session=session)
    return client, session


class _StubSession:
    """Returns one fixed payload (or raises), regardless of slug."""

    def __init__(self, payload, status_code=200):
        self.headers = {}
        self.calls = []
        self._payload = payload
        self._status_code = status_code

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        return FakeResponse(self._payload, status_code=self._status_code)


def _valid_envelope(**over) -> dict:
    env = {
        "items": [{"machine_id": "E201-01"}],
        "total": 1,
        "page": 1,
        "page_size": 500,
        "as_of_date": "2026-12-08",
        "data_max_at": "2026-12-08T14:40:13",
    }
    env.update(over)
    return env


def test_unknown_slug_rejected_before_http(fake):
    client, session = fake
    with pytest.raises(MmsViewUnavailable):
        client.get("bi/anything")
    assert session.calls == []


def test_unknown_param_rejected(fake):
    client, session = fake
    with pytest.raises(MmsBadParams):
        client.get("machines", evil="1 OR 1=1")
    assert session.calls == []


def test_missing_total_is_typed_error():
    env = _valid_envelope()
    del env["total"]
    session = _StubSession(env)
    client = MmsViewClient(base_url="http://x", api_key="SECRET", session=session)
    with pytest.raises(MmsViewUnavailable):
        client.get("machines")
    assert len(session.calls) == 1


@pytest.mark.parametrize("bad_total", [None, "12", True, 1.5])
def test_malformed_total_is_typed_error(bad_total):
    session = _StubSession(_valid_envelope(total=bad_total))
    client = MmsViewClient(base_url="http://x", api_key="SECRET", session=session)
    with pytest.raises(MmsViewUnavailable):
        client.get("machines")


def test_list_envelope_without_data_max_at_is_accepted():
    # Live server (2026-12-11): list envelopes carry no "data_max_at" key;
    # it comes only from the data-as-of anchor.
    env = _valid_envelope()
    del env["data_max_at"]
    session = _StubSession(env)
    client = MmsViewClient(base_url="http://x", api_key="SECRET", session=session)
    assert client.get("machines")["items"] == env["items"]


@pytest.mark.parametrize("missing_key", ["total", "items", "page", "page_size", "as_of_date"])
def test_missing_envelope_key_is_typed_error(missing_key):
    env = _valid_envelope()
    del env[missing_key]
    session = _StubSession(env)
    client = MmsViewClient(base_url="http://x", api_key="SECRET", session=session)
    with pytest.raises(MmsViewUnavailable):
        client.get("machines")


def test_key_never_in_repr(fake):
    client, _session = fake
    assert "SECRET" not in repr(client)


def test_unset_url_is_typed_error_on_use(monkeypatch):
    monkeypatch.setattr(mms_config, "VIEW_API_URL", "")
    session = FakeViewsSession(envelopes=_envelopes())
    client = MmsViewClient(api_key="SECRET", session=session)  # must NOT raise
    with pytest.raises(MmsViewUnavailable):
        client.get("machines")
    assert session.calls == []


def test_no_api_key_uses_keyless_server():
    # Live dev server runs without a key (specs/026 api.md §1): a client
    # with only base_url must work and send no X-API-Key header.
    session = FakeViewsSession(envelopes=_envelopes(), anchor=_anchor_payload())
    client = MmsViewClient(base_url="http://x", api_key="", session=session)
    assert "X-API-Key" not in session.headers
    anchor = client.get_anchor()
    assert anchor.as_of_date == date(2026, 12, 8)
    env = client.get("machines")
    assert env["total"] == 2
    assert len(session.calls) == 2


def test_api_key_header_sent_when_configured(fake):
    _client, session = fake
    assert session.headers["X-API-Key"] == "SECRET"


def test_http_401_maps_to_unavailable_with_status():
    session = FakeViewsSession(envelopes=_envelopes(), fail_status=401)
    client = MmsViewClient(base_url="http://x", api_key="SECRET", session=session)
    with pytest.raises(MmsViewUnavailable) as ei:
        client.get("machines")
    assert ei.value.status == 401
    assert "SECRET" not in str(ei.value)


def test_get_returns_envelope_rows_passthrough(fake):
    client, _session = fake
    env = client.get("machines")
    assert env["total"] == 2
    assert env["items"][0] == {
        "machine_id": "E201-01",
        "machine_type_id": "A301",
        "machine_type_name": "Dryer",
        "is_type_inferred": True,
        "is_in_catalog": True,
        "is_active": True,
        "shift_count": 42,
        "last_data_at": "2026-12-08T14:40:13",
    }
    assert env["as_of_date"] == "2026-12-08"


# --- S1 Task 2: anchor cache, drift-guarded pagination, guarded views ---


def _anchor_payload(**over) -> dict:
    payload = json.loads((FIX / "anchor.json").read_text(encoding="utf-8"))
    payload.update(over)
    return payload


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _anchor_client(session, clock=None, ttl_s=60):
    return MmsViewClient(
        base_url="http://x", api_key="SECRET", session=session, clock=clock, ttl_s=ttl_s
    )


def test_anchor_cached_within_ttl():
    clock = _Clock()
    session = FakeViewsSession(envelopes=_envelopes(), anchor=_anchor_payload())
    client = _anchor_client(session, clock=clock)
    first = client.get_anchor()
    assert first.as_of_date == date(2026, 12, 8)
    assert first.data_max_at == datetime(2026, 12, 8, 14, 40, 13)
    assert first.extracted_at == datetime(2026, 12, 9, 8, 0, 0)
    second = client.get_anchor()
    assert second is first
    assert len(session.calls) == 1
    assert session.calls[0][0].endswith("/data-as-of")
    clock.t += 61  # past ttl_s=60
    third = client.get_anchor()
    assert third == first
    assert len(session.calls) == 2
    client.get_anchor(force=True)
    assert len(session.calls) == 3


def test_anchor_malformed_is_typed_error():
    payload = _anchor_payload()
    del payload["data_max_at"]
    session = _StubSession(payload)
    client = _anchor_client(session)
    with pytest.raises(MmsViewUnavailable):
        client.get_anchor()
    assert client.last_anchor is None
    bad_date = _StubSession(_anchor_payload(as_of_date="08/12/2026"))
    with pytest.raises(MmsViewUnavailable):
        _anchor_client(bad_date).get_anchor()


def test_anchor_space_separator_and_missing_extracted_at():
    payload = _anchor_payload(data_max_at="2026-12-08 14:40:13")
    del payload["extracted_at"]
    client = _anchor_client(FakeViewsSession(envelopes=_envelopes(), anchor=payload))
    anchor = client.get_anchor()
    assert anchor.data_max_at == datetime(2026, 12, 8, 14, 40, 13)
    assert anchor.extracted_at is None


def test_drift_mid_pagination_fails():
    # machines fixture has 2 rows; page_size=1 forces a second page.
    session = FakeViewsSession(envelopes=_envelopes(), drift_on_page=2)
    client = MmsViewClient(base_url="http://x", api_key="SECRET", session=session)
    with pytest.raises(MmsViewUnavailable):
        client.fetch_all("machines", page_size=1)
    assert len(session.calls) == 2


def test_fetch_all_collects_pages_and_total():
    session = FakeViewsSession(envelopes=_envelopes())
    client = MmsViewClient(base_url="http://x", api_key="SECRET", session=session)
    rows = client.fetch_all("machines", page_size=1)
    assert [r["machine_id"] for r in rows] == ["E201-01", "E201-02"]
    assert len(session.calls) == 2
    rows_default = client.fetch_all("machines")
    assert len(rows_default) == 2
    assert session.calls[-1][1]["page_size"] == 500


def test_guarded_view_requires_filters():
    session = FakeViewsSession(envelopes=_envelopes())
    client = MmsViewClient(base_url="http://x", api_key="SECRET", session=session)
    with pytest.raises(MmsBadParams):
        client.fetch_all("downtime")
    with pytest.raises(MmsBadParams):
        client.fetch_all("downtime", machine_id="E201-01")
    with pytest.raises(MmsBadParams):
        client.fetch_all("pm-tasks", overdue_only=False)
    with pytest.raises(MmsBadParams):
        client.fetch_all("monitor-latest")
    assert session.calls == []
    # overdue_only=True satisfies the pm-tasks guard; HTTP is reached.
    rows = client.fetch_all("pm-tasks", overdue_only=True)
    assert len(rows) == 2
    assert len(session.calls) == 1
    # A present status_code=0 also satisfies it (presence, not truthiness).
    assert len(client.fetch_all("pm-tasks", status_code=0)) == 2
    assert len(client.fetch_all("monitor-latest", machine_id="E201-01")) == 2


def test_get_also_guards():
    session = FakeViewsSession(envelopes=_envelopes())
    client = MmsViewClient(base_url="http://x", api_key="SECRET", session=session)
    with pytest.raises(MmsBadParams):
        client.get("downtime")
    assert session.calls == []
    env = client.get(
        "downtime", machine_id="E201-01", from_date="2026-12-07", to_date="2026-12-07"
    )
    assert env["total"] == 2


def test_last_anchor_survives_failed_refresh():
    clock = _Clock()
    session = FakeViewsSession(envelopes=_envelopes(), anchor=_anchor_payload())
    client = _anchor_client(session, clock=clock)
    assert client.last_anchor is None
    first = client.get_anchor()
    assert client.last_anchor == first
    client.s = FakeViewsSession(envelopes=_envelopes(), fail_status=503)
    with pytest.raises(MmsViewUnavailable):
        client.get_anchor(force=True)
    assert client.last_anchor == first
