"""SPC client and read-only gate. Fake transport and invented data only."""

import sys
from pathlib import Path
from urllib.parse import urlsplit

import pytest
import requests

from src.integrations.spc.client import SpcClient, SpcError
from src.integrations.spc.readonly import (
    SPC_READ_PATHS,
    readonly_spc_client,
    spc_allow,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agents" / "agent-platform" / "agent"))
from agent_core.readonly_session import ReadOnlyViolation  # noqa: E402

BASE = "http://spc.invalid"

LIST_METHODS = ("link_checksheets", "apns", "machines", "lots")


def response(status, body):
    r = requests.Response()
    r.status_code = status
    r.encoding = "utf-8"
    if isinstance(body, str):
        r._content = body.encode("utf-8")
    else:
        r._content = requests.compat.json.dumps(body).encode("utf-8")
    return r


class FakeSession:
    def __init__(self, status=200, body=None, error=None):
        self.status, self.body, self.error = status, body, error
        self.calls = []

    def get(self, url, params=None, **kw):
        self.calls.append((url, params, kw))
        if self.error:
            raise self.error
        return response(self.status, self.body)


def fake(status=200, body=None, error=None):
    return FakeSession(status, body, error)


def envelope(data, code=200):
    return {"code": code, "message": "ok", "data": data}


def call(client, name):
    method = getattr(client, name)
    if name == "link_checksheets":
        return method()
    if name in ("main", "data"):
        return method("025001", "2026-12")
    return method("025001")


ALL_METHODS = LIST_METHODS + ("main", "data", "x_chart", "machine_lock")

GOOD_BODIES = {
    "link_checksheets": envelope([{"CATEGORY_ID": "025001"}]),
    "apns": envelope([{"Apn": "APN-X"}]),
    "machines": envelope([{"Machine_Id": "M-X"}]),
    "lots": envelope([{"Lot_Id": "LOT-X"}]),
    "machine_lock": envelope(["0"]),
    "main": {"Data_Master": {"TypeRSMR": "R"}},
    "data": [[{"Values": 1.5}]],
    "x_chart": {"Data": [], "USL": 5},
}


# --- gate ---------------------------------------------------------------------

@pytest.mark.parametrize("method,path", [
    ("POST", "/api/v1/spc/SPC_Data"), ("PUT", "/api/v1/spc/SPC_Main"),
    ("DELETE", "/api/v1/spc/SPC_Data"), ("GET", "/api/v1/mms/users"),
    ("GET", "/api/v1/spc/SPC_Excel"),
    ("GET", "/api/v1/spc/SPC_Error/GetMachineAndLotBlocks")])
def test_gate_refuses(method, path):
    assert spc_allow(method, path) is False


def test_read_paths_are_a_closed_list():
    assert SPC_READ_PATHS == {
        "/api/v1/spc/SPC_LinkChecksheet/GetAllLinkChecksheet",
        "/api/v1/spc/SPC_Main",
        "/api/v1/spc/SPC_Data",
        "/api/v1/spc/SPC_X_Chart",
        "/api/v1/spc/SPC_Data/GetListAPNByCategory",
        "/api/v1/spc/SPC_Data/GetListMachineByCategory",
        "/api/v1/spc/SPC_Data/GetListLotByCategory",
        "/api/v1/spc/SPC_Error/CheckMachineLockStatus",
    }
    assert all(spc_allow("GET", p) for p in SPC_READ_PATHS)


def test_session_blocks_post_before_network():
    c = readonly_spc_client(BASE)
    with pytest.raises(ReadOnlyViolation):
        c.session.post(BASE + "/api/v1/spc/SPC_Data")


def test_every_client_method_passes_the_real_gate():
    client = readonly_spc_client(BASE)
    seen = []

    def transport(request, **kw):
        path = urlsplit(request.url).path
        seen.append((request.method, path, request.headers["X-Client-Tag"]))
        name = next(n for n, p in PATHS.items() if p == path)
        r = response(200, GOOD_BODIES[name])
        r.request, r.url = request, request.url
        return r

    client.session._transport = transport
    for name in ALL_METHODS:
        call(client, name)
    assert {p for _, p, _ in seen} == SPC_READ_PATHS
    assert {(m, t) for m, _, t in seen} == {("GET", "svc-read")}


PATHS = {
    "link_checksheets": "/api/v1/spc/SPC_LinkChecksheet/GetAllLinkChecksheet",
    "main": "/api/v1/spc/SPC_Main",
    "data": "/api/v1/spc/SPC_Data",
    "x_chart": "/api/v1/spc/SPC_X_Chart",
    "apns": "/api/v1/spc/SPC_Data/GetListAPNByCategory",
    "machines": "/api/v1/spc/SPC_Data/GetListMachineByCategory",
    "lots": "/api/v1/spc/SPC_Data/GetListLotByCategory",
    "machine_lock": "/api/v1/spc/SPC_Error/CheckMachineLockStatus",
}


def test_client_has_no_department_block_lookup():
    assert not hasattr(SpcClient, "blocks")


# --- requests sent ------------------------------------------------------------

@pytest.mark.parametrize("name,params", [
    ("link_checksheets", None),
    ("main", {"Category_ID": "025001", "Month": "2026-12", "FolowType": "Month"}),
    ("data", {"Category_ID": "025001", "Month": "2026-12", "TypeSearch": "Month"}),
    ("x_chart", {"Category_ID": "025001"}),
    ("apns", {"Category_ID": "025001"}),
    ("machines", {"Category_ID": "025001"}),
    ("lots", {"Category_ID": "025001"}),
    ("machine_lock", {"machineId": "025001"}),
])
def test_request_url_and_params(name, params):
    session = fake(200, GOOD_BODIES[name])
    call(SpcClient(BASE + "/", session=session, timeout=7.0), name)
    (url, sent, kw), = session.calls
    assert url == BASE + PATHS[name]
    assert sent == params
    assert kw == {"timeout": 7.0, "allow_redirects": False}


# --- responses ----------------------------------------------------------------

def test_data_is_flattened():
    client = SpcClient(BASE, session=fake(200, [[{"Values": 1.5}], [{"Values": 2.5}]]))
    assert client.data("025001", "2026-12") == [{"Values": 1.5}, {"Values": 2.5}]


@pytest.mark.parametrize("body", [[], [[]]])
def test_data_empty(body):
    assert SpcClient(BASE, session=fake(200, body)).data("025001", "2026-12") == []


@pytest.mark.parametrize("name,expected", [
    ("apns", [{"Apn": "APN-X"}]),
    ("machine_lock", ["0"]),
    ("main", {"Data_Master": {"TypeRSMR": "R"}}),
    ("x_chart", {"Data": [], "USL": 5}),
])
def test_payload_returned(name, expected):
    assert call(SpcClient(BASE, session=fake(200, GOOD_BODIES[name])), name) == expected


@pytest.mark.parametrize("name", ALL_METHODS)
@pytest.mark.parametrize("status,body", [
    (500, "SECRET boom"),
    (404, {"type": "SECRET", "title": "Not Found", "status": 404}),
    (302, ""),
    (200, "SECRET,null"),
    (200, {"code": 500, "message": "SECRET", "data": []}),
    (200, {"code": 400, "message": "SECRET", "data": {"Month": ["SECRET"]}}),
    (200, {"code": 403, "message": "SECRET", "data": []}),
    (200, None),
    (200, "[\"SECRET\"]"),
    (200, {"unexpected": "SECRET"}),
])
def test_bad_response_is_spc_error(name, status, body):
    client = SpcClient(BASE, session=fake(status, body))
    with pytest.raises(SpcError) as e:
        call(client, name)
    assert "SECRET" not in str(e.value)


@pytest.mark.parametrize("name,body", [
    ("apns", envelope({"Apn": "APN-X"})),
    ("apns", envelope(["APN-X"])),
    ("main", {"Data_Master": None}),
    ("x_chart", {"Data": None}),
    ("data", [{"Values": 1.5}]),
    ("data", [["x"]]),
])
def test_wrong_shape_is_spc_error(name, body):
    with pytest.raises(SpcError):
        call(SpcClient(BASE, session=fake(200, body)), name)


def test_http_200_text_error_is_spc_error():
    client = SpcClient(BASE, session=fake(200, "Lỗi kết xuất,null"))
    with pytest.raises(SpcError) as e:
        client.x_chart("025001")
    assert "kết xuất" not in str(e.value)


def test_network_failure_is_spc_error_without_details():
    error = requests.ConnectionError("SECRET host unreachable")
    with pytest.raises(SpcError) as e:
        SpcClient(BASE, session=fake(error=error)).apns("025001")
    assert "SECRET" not in str(e.value)
    assert e.value.__cause__ is None and e.value.__suppress_context__
