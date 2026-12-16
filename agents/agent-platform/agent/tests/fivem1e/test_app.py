from fastapi.testclient import TestClient

from server import app


def test_health_reports_domain():
    res = TestClient(app).get("/agent/health")
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["service"] == "fivem1e-agent"
