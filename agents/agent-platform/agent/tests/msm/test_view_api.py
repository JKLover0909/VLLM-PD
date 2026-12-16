"""QA-ETL Views API client + oracle_views dispatcher (design 2026-11-25).

Fake session only, no network. Fixtures in ``fixtures/view_api/`` follow the
lowercase snake_case field names of ``09_API_REFERENCE.md`` §4.9-4.13.
"""
import json
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from domain.msm import config as msm_config
from domain.msm import trace
from domain.msm.insight import oracle_views
from domain.msm.insight.executive_report import build_executive_report
from domain.msm.insight.oracle_views import OracleUnavailable
from domain.msm.insight.view_api import ViewApiClient, ViewApiUnavailable, normalize_row
from domain.msm.tools import insight_tools

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "view_api"


def _fixture(name: str) -> dict:
    return json.loads((FIXTURE_DIR / f"{name}.json").read_text(encoding="utf-8"))


def _all_view_routes(**over) -> dict:
    routes = {
        "data-as-of": _fixture("data_as_of"),
        "equipment-status": _fixture("equipment_status"),
        "calibration-actions": _fixture("calibration_actions"),
        "calibration-forecast": _fixture("calibration_forecast"),
    }
    routes.update(over)
    return routes


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self.status_code = status_code
        self._payload = payload
        self.text = "" if status_code == 200 else "server error"

    def json(self):
        return self._payload


class FakeSession:
    """Serves fixture envelopes; records every call as (url, params, timeout)."""

    def __init__(self, routes=None, response=None):
        self.headers = {}
        self.calls = []
        self._routes = routes or {}
        self._response = response

    def get(self, url, params=None, timeout=None):
        self.calls.append({"url": url, "params": dict(params or {}), "timeout": timeout})
        if self._response is not None:
            return self._response
        slug = url.rsplit("/", 1)[-1]
        payload = self._routes[slug]
        if isinstance(payload, list):  # per-page envelopes for pagination tests
            page = (params or {}).get("page", 1)
            payload = payload[min(page, len(payload)) - 1]
        return FakeResponse(payload)


@pytest.fixture(autouse=True)
def _reset_view_client(monkeypatch):
    monkeypatch.setattr(oracle_views, "_view_client", None)


def test_allow_list_rejects_unknown_view():
    s = FakeSession()
    client = ViewApiClient(api_key="k", session=s)
    with pytest.raises(ViewApiUnavailable):
        client.get("unknown-view")
    assert s.calls == []


def test_bi_paths_unreachable():
    s = FakeSession()
    client = ViewApiClient(api_key="k", session=s)
    with pytest.raises(ViewApiUnavailable):
        client.get("bi/anything")
    with pytest.raises(ViewApiUnavailable):
        client.get("../bi/secret")
    assert s.calls == []


def test_normalize_lowercase_to_upper():
    assert normalize_row({"instrument_id": "M01", "days_to_due": 5}) == {
        "INSTRUMENT_ID": "M01",
        "DAYS_TO_DUE": 5,
    }


def test_malformed_item_raises_view_api_unavailable():
    s = FakeSession(routes={"equipment-status": {"view": "V", "items": ["bad"]}})
    client = ViewApiClient(api_key="k", session=s)
    with pytest.raises(ViewApiUnavailable) as ei:
        client.get("equipment-status")
    assert ei.value.status is None


def _eq_items(start: int, n: int, as_of: str = "2026-11-04") -> list[dict]:
    return [
        {
            "instrument_id": f"M{i:04d}",
            "instrument_name": f"Instrument {i}",
            "department_name": "PD",
            "is_active": "Y",
            "is_archive": "N",
            "calibration_status_calc": "Not due yet",
            "is_overdue": "N",
            "days_to_due": 30,
            "risk_level": "LOW",
            "as_of_date": as_of,
        }
        for i in range(start, start + n)
    ]


def test_pagination_page_size_500_until_total():
    routes = _all_view_routes(**{
        "equipment-status": [
            {"view": "V", "as_of_date": "2026-11-04", "page": 1, "page_size": 500,
             "total": 600, "items": _eq_items(0, 500)},
            {"view": "V", "as_of_date": "2026-11-04", "page": 2, "page_size": 500,
             "total": 600, "items": _eq_items(500, 100)},
        ],
    })
    s = FakeSession(routes=routes)
    client = ViewApiClient(api_key="k", session=s)
    data = client.fetch_all_views()
    assert len(data["equipment_status"]) == 600
    eq_calls = [c for c in s.calls if c["url"].endswith("/api/v1/equipment-status")]
    assert [c["params"]["page"] for c in eq_calls] == [1, 2]
    assert all(c["params"]["page_size"] == 500 for c in eq_calls)

    drift_routes = _all_view_routes(**{
        "equipment-status": [
            {"view": "V", "as_of_date": "2026-11-04", "page": 1, "page_size": 500,
             "total": 600, "items": _eq_items(0, 500)},
            {"view": "V", "as_of_date": "2026-11-05", "page": 2, "page_size": 500,
             "total": 600, "items": _eq_items(500, 100)},
        ],
    })
    s2 = FakeSession(routes=drift_routes)
    client2 = ViewApiClient(api_key="k", session=s2)
    with pytest.raises(ViewApiUnavailable):
        client2.fetch_all_views()


def test_data_as_of_sends_no_params():
    s = FakeSession(routes=_all_view_routes())
    client = ViewApiClient(api_key="k", session=s)
    client.fetch_all_views()
    as_of_calls = [c for c in s.calls if c["url"].endswith("/api/v1/data-as-of")]
    assert len(as_of_calls) == 1
    assert as_of_calls[0]["params"] == {}  # §4.10: no page/page_size/fields


def test_key_not_in_repr_or_error():
    key = "super-secret-key-123"
    client = ViewApiClient(
        api_key=key, session=FakeSession(response=FakeResponse({}, status_code=401)))
    assert key not in repr(client)
    with pytest.raises(ViewApiUnavailable) as ei:
        client.get("equipment-status")
    assert ei.value.status == 401
    assert key not in str(ei.value)


def test_key_not_logged(monkeypatch, caplog):
    key = "super-secret-key-123"
    monkeypatch.setattr(msm_config, "VIEW_API_KEY", key)
    broken = ViewApiClient(
        api_key=key, session=FakeSession(response=FakeResponse({}, status_code=503)))
    monkeypatch.setattr(oracle_views, "_view_client", broken)
    with patch.object(oracle_views, "_fetch_oracle", return_value={"data_as_of": []}):
        with caplog.at_level(logging.WARNING):
            oracle_views.fetch_all_views()
    assert key not in caplog.text
    fallback_rows = [r for r in trace.TRACE if r["event"] == "view_api.fallback"]
    assert fallback_rows
    assert key not in json.dumps(fallback_rows[-1], default=str)


def test_cache_hit_within_ttl_and_refetch_after():
    s = FakeSession(routes=_all_view_routes())
    t = {"v": 100.0}
    client = ViewApiClient(api_key="k", session=s, ttl_s=300, clock=lambda: t["v"])
    client.fetch_all_views()
    client.fetch_all_views()
    assert len(s.calls) == 4  # one call per view; second snapshot served from cache
    t["v"] += 301  # past ttl_s=300
    client.fetch_all_views()
    assert len(s.calls) == 8


def test_http_503_raises_view_api_unavailable_subclass_of_oracle():
    client = ViewApiClient(
        api_key="k", session=FakeSession(response=FakeResponse({}, status_code=503)))
    with pytest.raises(ViewApiUnavailable) as ei:
        client.get("equipment-status")
    assert isinstance(ei.value, OracleUnavailable)
    assert ei.value.status == 503


def test_empty_key_uses_oracle_path(monkeypatch):
    monkeypatch.setattr(msm_config, "VIEW_API_KEY", "")
    with patch.object(oracle_views, "_fetch_oracle", return_value={"data_as_of": []}) as fo:
        data = oracle_views.fetch_all_views()
    fo.assert_called_once_with(None)
    assert data["_source"] == "oracle"
    assert data["data_as_of"] == []


def test_key_set_uses_api(monkeypatch):
    monkeypatch.setattr(msm_config, "VIEW_API_KEY", "secret")
    stub = MagicMock()
    stub.fetch_all_views.return_value = {
        "data_as_of": [], "equipment_status": [],
        "calibration_action": [], "calibration_forecast": [],
    }
    monkeypatch.setattr(oracle_views, "_view_client", stub)
    data = oracle_views.fetch_all_views()
    stub.fetch_all_views.assert_called_once_with()
    assert data["_source"] == "api"


def test_api_down_falls_back_to_oracle(monkeypatch, caplog):
    monkeypatch.setattr(msm_config, "VIEW_API_KEY", "secret")
    stub = MagicMock()
    stub.fetch_all_views.side_effect = ViewApiUnavailable("down", status=503)
    monkeypatch.setattr(oracle_views, "_view_client", stub)
    with patch.object(oracle_views, "_fetch_oracle", return_value={"data_as_of": []}) as fo:
        with caplog.at_level(logging.WARNING):
            data = oracle_views.fetch_all_views()
    fo.assert_called_once_with(None)
    assert data["_source"] == "oracle"
    assert "view_api.fallback" in caplog.text


def test_explicit_conn_forces_oracle(monkeypatch):
    monkeypatch.setattr(msm_config, "VIEW_API_KEY", "secret")
    conn = object()
    with patch.object(oracle_views, "_fetch_oracle", return_value={"data_as_of": []}) as fo:
        data = oracle_views.fetch_all_views(conn=conn)
    fo.assert_called_once_with(conn)
    assert data["_source"] == "oracle"


def test_fallback_labels_oracle():
    views = {
        key: [normalize_row(r) for r in _fixture(name)["items"]]
        for key, name in [
            ("data_as_of", "data_as_of"),
            ("equipment_status", "equipment_status"),
            ("calibration_action", "calibration_actions"),
            ("calibration_forecast", "calibration_forecast"),
        ]
    }
    fetcher = lambda: {**views, "_source": "oracle"}  # noqa: E731  (fallback result shape)
    artifact, _, _ = build_executive_report(fetcher=fetcher, language="vi")
    assert any("Oracle FREEPDB1" in g for g in artifact["governance"])
    assert not any("QA-ETL Views API" in g for g in artifact["governance"])


def test_executive_report_with_api_fixtures():
    client = ViewApiClient(api_key="k", session=FakeSession(routes=_all_view_routes()))
    views = {**client.fetch_all_views(), "_source": "api"}
    fetcher = lambda: views  # noqa: E731

    artifact_vi, pills_vi, _ = build_executive_report(fetcher=fetcher, language="vi")
    assert "Nguồn: QA-ETL Views API, dữ liệu tới 2026-11-04." in artifact_vi["governance"]
    assert artifact_vi["kpis"][0]["value"] == "66,7%"  # 2/3 eligible instruments compliant
    assert pills_vi and pills_vi[0]["mid"] == "MSM-001"

    artifact_ja, _, _ = build_executive_report(fetcher=fetcher, language="ja")
    assert "出典: QA-ETL Views API（2026-11-04時点のデータ）" in artifact_ja["governance"]

    res_urgent = insight_tools.get_urgent_actions(None, language="vi", _fetcher=fetcher)
    assert "error" not in res_urgent
    assert res_urgent["_view"]["total"] == 3

    res_fc = insight_tools.get_workload_forecast(None, language="vi", _fetcher=fetcher)
    assert "error" not in res_fc
    assert res_fc["_view"]["total"] == 12
    assert res_fc["_view"]["rows"][0][1] == 2  # Nov: 1 due + 1 overdue carryover
