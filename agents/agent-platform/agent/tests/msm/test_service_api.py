"""Service API: insight runner (busy guard, deadline, last-good snapshot)."""
import sys
import threading
import time
from pathlib import Path

import pytest

APPS = Path(__file__).resolve().parents[2] / "apps" / "msm"
if str(APPS) not in sys.path:
    sys.path.insert(0, str(APPS))

import service_api  # noqa: E402


@pytest.fixture(autouse=True)
def _runners():
    service_api.reset_runners()
    yield
    service_api.reset_runners()


def _result(seen=40, partial=False, computed_at="2026-11-04T09:00:00+07:00", calls=7):
    return {"insight": "stuck", "computed_at": computed_at, "partial": partial,
            "coverage": {"machines_seen": seen, "pagination_total": seen,
                         "per_machine_errors": 0},
            "source_calls": calls, "cards": []}


def _runner(fn, max_s=5.0, min_machines=10, max_drop=0.2):
    return service_api.InsightRunner("stuck", fn, max_s=max_s,
                                     min_machines=min_machines, max_drop=max_drop)


def test_second_request_busy_503_under_1s():
    started, gate = threading.Event(), threading.Event()

    def fn(client):
        started.set()
        assert gate.wait(5)
        return _result()

    runner = _runner(fn)
    out = {}
    worker = threading.Thread(target=lambda: out.update(result=runner.run(None)))
    worker.start()
    assert started.wait(2)
    t0 = time.perf_counter()
    with pytest.raises(service_api.Busy):
        runner.run(None)
    assert time.perf_counter() - t0 < 1
    gate.set()
    worker.join(2)
    assert runner.metrics["busy"] == 1
    assert out["result"] == _runner(fn).run(None)


def test_deadline_marks_failed_and_keeps_last_good():
    calls = []

    def fn(client):
        calls.append(1)
        if len(calls) == 1:
            return _result(computed_at="first")
        time.sleep(0.4)
        return _result(computed_at="late")

    runner = _runner(fn, max_s=0.2)
    runner.run(None)
    with pytest.raises(service_api.Deadline):
        runner.run(None)
    snap = runner.snapshot()
    assert snap["stale"] is True
    assert snap["computed_at"] == "first"
    assert runner.state == "failed"


def test_late_thread_does_not_overwrite_last_good():
    calls = []
    done = threading.Event()

    def fn(client):
        calls.append(1)
        if len(calls) == 1:
            return _result(computed_at="first", seen=40)
        time.sleep(0.3)
        done.set()
        return _result(computed_at="late", seen=99)

    runner = _runner(fn, max_s=0.1)
    runner.run(None)
    with pytest.raises(service_api.Deadline):
        runner.run(None)
    assert done.wait(2)
    time.sleep(0.05)                       # let the late thread's finally release the lock
    snap = runner.snapshot()
    assert snap["computed_at"] == "first"
    assert runner.last_complete_count == 40


def test_success_replaces_last_good():
    calls = []

    def fn(client):
        calls.append(1)
        return _result(computed_at=f"run-{len(calls)}")

    runner = _runner(fn)
    runner.run(None)
    runner.run(None)
    assert runner.snapshot()["computed_at"] == "run-2"


def test_partial_run_does_not_update_baseline_count():
    calls = []

    def fn(client):
        calls.append(1)
        return _result(seen=40) if len(calls) == 1 else _result(seen=20, partial=True)

    runner = _runner(fn)
    runner.run(None)
    out = runner.run(None)
    assert out["baseline"]["previous"] == 40
    assert runner.last_complete_count == 40


def test_baseline_stamped_into_result_and_failed_baseline_visible():
    calls = []

    def fn(client):
        calls.append(1)
        return _result(seen=40) if len(calls) == 1 else _result(seen=20)

    runner = _runner(fn)
    runner.run(None)
    out = runner.run(None)
    assert out["baseline"]["ok"] is False
    assert out["baseline"]["reason"] == "drop"


def test_env_thresholds_used(monkeypatch):
    monkeypatch.setenv("SERVICE_BASELINE_MIN_MACHINES", "50")
    monkeypatch.setenv("SERVICE_BASELINE_MAX_DROP", "0.5")
    runner = service_api.get_runner("pic_load")
    assert runner.min_machines == 50
    assert runner.max_drop == 0.5
    assert service_api.get_runner("pic_load") is runner


def test_counters_under_concurrency():
    runner = _runner(lambda client: _result())
    barrier = threading.Barrier(20)

    def go():
        barrier.wait()
        try:
            runner.run(None)
        except service_api.Busy:
            pass

    threads = [threading.Thread(target=go) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    metrics = runner.metrics
    assert metrics["runs"] + metrics["busy"] == 20
    assert metrics["failures"] == 0


# ---------------- routes and token

import ast  # noqa: E402
import json  # noqa: E402
from types import SimpleNamespace  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402

import deps  # noqa: E402
import server  # noqa: E402
from fakes import FakeServiceClient  # noqa: E402
from domain.msm import config, rules as msm_rules, trace  # noqa: E402
from domain.msm.client import MsmApiError  # noqa: E402

AUTH = {"Authorization": "Bearer t-secret"}
D = msm_rules.parse_date


def _service_tables():
    return {
        "MSM_MACHINE_GET_001": [
            {"machineId": "M1", "machineName": "Máy 1", "status": "Active",
             "calibrationStatus": "Not due yet", "nextCalibration": D("2027-06-01"),
             "pic": ""},
        ],
    }


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setenv("MSM_SERVICE_TOKEN", "t-secret")
    client = FakeServiceClient(_service_tables())
    monkeypatch.setattr(service_api, "get_client", lambda: client)
    service_api.reset_runners()
    yield SimpleNamespace(http=TestClient(server.app), client=client, monkeypatch=monkeypatch)
    service_api.reset_runners()


class _StubRunner:
    def __init__(self, exc):
        self.exc = exc

    def run(self, client):
        raise self.exc

    def snapshot(self):
        return {"computed_at": "old", "stale": True}


# TOKEN constants for B8 proofs
REAL_CLIENT_FOR_TOKEN = deps.client_for_token


def test_no_header_401(api):
    r = api.http.get("/service/insights?name=stuck")
    assert r.status_code == 401
    assert r.json()["detail"] == "service token required"


def test_wrong_token_401(api):
    r = api.http.get("/service/insights?name=stuck",
                     headers={"Authorization": "Bearer wrong"})
    assert r.status_code == 401


def test_empty_config_503_disabled(api):
    """The token of another domain is rejected exactly as any wrong token (FR-009)."""
    api.monkeypatch.setenv("MSM_SERVICE_TOKEN", "")
    r = api.http.get("/service/insights?name=stuck", headers=AUTH)
    assert r.status_code == 503
    assert r.json()["detail"] == "service_disabled"


def test_non_ascii_header_401_not_500(api):
    r = api.http.get("/service/insights?name=stuck",
                     headers={"Authorization": "Bearer é".encode("latin-1")})
    assert r.status_code == 401


def test_insights_ok_envelope_fields(api):
    r = api.http.get("/service/insights?name=stuck", headers=AUTH)
    assert r.status_code == 200, r.text
    body = r.json()
    for key in ("computed_at", "partial", "coverage", "baseline", "cards",
                "source_calls", "metrics", "stale"):
        assert key in body
    assert body["baseline"] is not None
    assert body["insight"] == "stuck"


def test_insights_no_name_returns_both(api):
    r = api.http.get("/service/insights", headers=AUTH)
    assert r.status_code == 200, r.text
    body = r.json()
    assert {x["insight"] for x in body["results"]} == {"pic_load", "stuck"}
    assert body["errors"] == []


def test_invalid_name_422(api):
    r = api.http.get("/service/insights?name=nope", headers=AUTH)
    assert r.status_code == 422


def test_busy_returns_503_with_last_good_stale(api):
    api.monkeypatch.setattr(service_api, "get_runner",
                            lambda name: _StubRunner(service_api.Busy()))
    r = api.http.get("/service/insights?name=stuck", headers=AUTH)
    assert r.status_code == 503
    assert r.json()["detail"] == "busy"
    assert r.json()["last_good"]["stale"] is True


def test_deadline_returns_504_with_last_good(api):
    api.monkeypatch.setattr(service_api, "get_runner",
                            lambda name: _StubRunner(service_api.Deadline()))
    r = api.http.get("/service/insights?name=stuck", headers=AUTH)
    assert r.status_code == 504
    assert r.json()["detail"] == "deadline"
    assert r.json()["last_good"]["stale"] is True


def test_upstream_500_returns_502_with_last_good(api):
    first = api.http.get("/service/insights?name=stuck", headers=AUTH)
    assert first.status_code == 200
    api.client.fail["MSM_MACHINE_GET_001"] = RuntimeError("boom")
    r = api.http.get("/service/insights?name=stuck", headers=AUTH)
    assert r.status_code == 502
    assert r.json()["detail"] == "upstream"
    assert r.json()["last_good"]["computed_at"] == first.json()["computed_at"]
    assert r.json()["last_good"]["stale"] is True


def test_upstream_auth_401(api):
    api.client.fail["MSM_MACHINE_GET_001"] = MsmApiError("signin 401: x")
    r = api.http.get("/service/insights?name=stuck", headers=AUTH)
    assert r.status_code == 401
    assert r.json()["detail"] == "upstream_auth"


def test_service_call_trace_line_has_client_tag_and_no_token(api):
    trace.TRACE.clear()
    assert api.http.get("/service/insights?name=stuck", headers=AUTH).status_code == 200
    rows = [r for r in trace.TRACE if r["event"] == "service.call"]
    assert rows
    assert rows[-1]["client"] == "svc-read"
    assert "t-secret" not in json.dumps(rows[-1], ensure_ascii=False)


def test_metrics_counters_and_alias(api):
    assert api.http.get("/service/insights?name=stuck", headers=AUTH).status_code == 200
    one = api.http.get("/service/metrics", headers=AUTH)
    two = api.http.get("/metrics", headers=AUTH)
    assert one.status_code == 200 and two.status_code == 200
    assert one.json() == two.json()
    stuck = one.json()["insights"]["stuck"]
    assert set(stuck) == {"runs", "failures", "busy", "last_duration_s",
                          "last_source_calls", "state"}
    assert stuck["runs"] == 1 and stuck["state"] == "idle"
    assert stuck["last_source_calls"] == api.client.calls
    assert one.json()["insights"]["pic_load"]["runs"] == 0
    assert one.json()["insights"]["pic_load"]["state"] == "idle"


def test_status_rows_route(api):
    r = api.http.get("/service/status-rows", headers=AUTH)
    assert r.status_code == 200
    body = r.json()
    rows = {row["id"]: row for row in body["rows"]}
    assert rows["overview:total"]["value"] == 1
    assert body["scope"] == "all"
    for key in ("computed_at", "partial", "coverage"):
        assert key in body


_FORBIDDEN = ("chainlit", "deps", "domain.msm.llm", "domain.msm.service",
              "domain.msm.graph", "domain.msm.toolbox", "domain.msm.actions")


def _imports(path):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module)
            names += [f"{node.module}.{a.name}" for a in node.names]
    return names


def test_service_modules_import_no_chat_or_llm_module():
    agent = Path(__file__).resolve().parents[2]
    for rel in ("apps/msm/service_api.py", "domain/msm/insight/service_insights.py"):
        for name in _imports(agent / rel):
            for bad in _FORBIDDEN:
                assert not (name == bad or name.startswith(bad + ".")), (rel, name)


# ---------------- domain card

def test_card_keys_and_values(api):
    r = api.http.get("/service/card", headers=AUTH)
    assert r.status_code == 200, r.text
    card = r.json()
    assert set(card) == {"id", "display_name", "version", "experimental", "summary_vi", "summary_en",
                         "entities", "join_keys", "example_questions", "insights",
                         "guidance", "answer_mode"}
    assert card["id"] == "msm"
    assert card["display_name"] == "MSM"
    assert card["version"] == "0.1"
    assert card["experimental"] is True
    assert card["join_keys"] == []
    assert len(card["example_questions"]) == 5
    assert card["answer_mode"] == "agent"
    assert card["insights"] == ["pic_load", "stuck"]
    assert card["entities"] == ["thiết bị đo", "hiệu chuẩn", "MSA", "phán định", "PIC"]
    assert card["guidance"] == ["Trạng thái hiển thị tính theo quy tắc của web MSM.",
                                "Số liệu luôn lấy từ hệ thống MSM, không suy đoán."]


# ---------------- token separation proofs
# These are proof tests of existing behaviour: they pass on the first run and cannot
# fail first (the rejection path predates this feature).

def test_service_token_on_user_route_rejected(api):
    """Proof: a service token is not a user JWT. MsmClient.from_token raises IndexError
    on a string without dots (client.py:47); deps.client_for_token maps that to 401."""
    from fastapi import Depends, FastAPI
    from fastapi.testclient import TestClient as _TestClient

    api.monkeypatch.setattr(deps, "client_for_token", REAL_CLIENT_FOR_TOKEN)
    app = FastAPI()

    @app.get("/agent/dummy")
    def dummy(auth=Depends(deps.current_client)):
        return {"ok": True}

    r = _TestClient(app).get("/agent/dummy", headers={"Authorization": "Bearer t-secret"})
    assert r.status_code == 401


def test_user_jwt_on_service_route_rejected(api):
    """Proof: a user JWT is not the service token (MSM_SERVICE_TOKEN=t-secret is set)."""
    r = api.http.get("/service/insights?name=stuck",
                     headers={"Authorization": "Bearer a.b.c"})
    assert r.status_code == 401
    assert r.json()["detail"] == "service token required"
