"""ISSUE-009: Swagger UI chỉ gửi Authorization khi khai báo qua securitySchemes."""
import sys
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

APPS = Path(__file__).resolve().parents[2] / "apps" / "msm"
if str(APPS) not in sys.path:
    sys.path.insert(0, str(APPS))

import deps  # noqa: E402


def test_openapi_uses_bearer_scheme_not_header_param():
    import server
    spec = server.app.openapi()
    assert spec["components"]["securitySchemes"]["HTTPBearer"] == {"type": "http", "scheme": "bearer"}
    for path, ops in spec["paths"].items():
        for op in ops.values():
            for p in op.get("parameters", []):
                assert p["name"].lower() != "authorization", path
    assert spec["paths"]["/agent/v1/threads"]["post"]["security"] == [{"HTTPBearer": []}]


def test_get_auth_token_normalises_bearer():
    app = FastAPI()

    @app.get("/x")
    def x(a: str | None = Depends(deps.get_auth_token)):
        return {"a": a}

    c = TestClient(app)
    assert c.get("/x", headers={"Authorization": "Bearer abc"}).json() == {"a": "Bearer abc"}
    assert c.get("/x", headers={"Authorization": "Bearer Bearer abc"}).json() == {"a": "Bearer abc"}
    assert c.get("/x", headers={"Authorization": "Basic zzz"}).json() == {"a": None}
    assert c.get("/x").json() == {"a": None}
