"""CatalogClient: allow-list, TTL cache, disabled mode, key hygiene (design Tier B, C8/C2-C6)."""
import logging

import pytest

from domain.fivem1e.catalog import ALLOWED_VIEWS, CatalogClient, CatalogDisabled
from domain.fivem1e.client import Fivem1eApiError
from fivem1e_fakes import FakeCatalogSession

AS_OF = {
    "view": "V_5M1E_DATA_AS_OF",
    "as_of_date": "2026-11-10",
    "data_status": "OK",
    "items": [{
        "AS_OF_DATE": "2026-11-10",
        "STATUS": "OK",
        "SOURCE_LAST_INPUT_AT": "2026-10-12T00:00:00",
        "SOURCE_LAG_DAYS": 29,
    }],
}

STEP_PERF = {
    "view": "V_5M1E_STEP_PERFORMANCE",
    "as_of_date": "2026-11-10",
    "data_status": "OK",
    "total": 1,
    "items": [{"STEP_ID": "03", "BOTTLENECK_RANK": 1, "STUCK_COUNT": 5}],
}


def make_client(payloads=None, key="k-test") -> tuple[CatalogClient, FakeCatalogSession]:
    session = FakeCatalogSession(payloads or {"step-performance": STEP_PERF, "data-as-of": AS_OF})
    client = CatalogClient(api_key=key, session=session, ttl_s=300)
    return client, session


def test_allow_list_blocks_pii_views():
    client, session = make_client()
    for view in ("history-bi", "mail-bi", "people-change-bi"):
        with pytest.raises(Fivem1eApiError):
            client.get(view)
    assert not any(call[0].endswith(view) for call in session.calls for view in
                   ("history-bi", "mail-bi", "people-change-bi"))


def test_allow_list_has_the_design_views():
    assert ALLOWED_VIEWS == frozenset({
        "report-progress", "step-progress", "step-performance", "volume-monthly",
        "workload-by-person", "data-as-of", "step-def", "department",
    })


def test_disabled_mode_raises_catalog_disabled():
    client, session = make_client(key="")
    with pytest.raises(CatalogDisabled):
        client.get("step-performance")
    assert session.calls == []


def test_key_never_in_repr_or_logs():
    client, _ = make_client(key="secret-key-123")
    assert "secret-key-123" not in repr(client)
    logger = logging.getLogger("fivem1e-test-catalog")
    records: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(self.format(record))

    logger.addHandler(Capture())
    logger.setLevel(logging.DEBUG)
    logger.debug("client: %r", client)
    logger.debug("client: %s", client)
    assert all("secret-key-123" not in line for line in records)


def test_get_returns_rows_with_as_of_and_lag():
    client, session = make_client()
    out = client.get("step-performance", bottleneck_rank=1)
    assert out["rows"] == STEP_PERF["items"]
    assert out["as_of_date"] == "2026-11-10"
    assert out["source_lag_days"] == 29
    assert out["data_status"] == "OK"
    # one HTTP call per distinct view (view + data-as-of), params travel as query
    views = [call[0] for call in session.calls]
    assert views.count("step-performance") == 1
    assert session.calls[0][1] == {"bottleneck_rank": 1}


def test_ttl_cache_serves_repeat_calls_until_expiry():
    client, session = make_client()
    now = [100.0]
    client.clock = lambda: now[0]
    client.get("step-performance")
    client.get("step-performance")
    assert len(session.calls) == 2  # step-performance + data-as-of, both cached after
    client.get("step-performance")
    assert len(session.calls) == 2
    now[0] += 301.0
    client.get("step-performance")
    assert len(session.calls) == 4


def test_http_error_raises_fivem1e_api_error():
    client, _ = make_client()
    client.s.status = 503
    with pytest.raises(Fivem1eApiError):
        client.get("step-performance")
