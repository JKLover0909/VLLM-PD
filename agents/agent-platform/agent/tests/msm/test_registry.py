import inspect
import json
from pathlib import Path

import pytest

from fakes import FakeClient
from domain.msm import tools
from domain.msm.actions import ValidationError
from domain.msm.client import MsmApiError, MsmAuthError
from domain.msm.tools import Toolbox, registry

DATA = Path(__file__).parent / "data"


def test_schemas_identical_to_v1():
    """19 tool của v1 giữ nguyên từng ký tự và thứ tự; tool mới (002) chỉ được THÊM, không sửa tool cũ."""
    with (DATA / "schemas_v1.json").open(encoding="utf-8") as f:
        v1 = json.load(f)
    names = {s["function"]["name"] for s in v1}
    assert [s for s in tools.SCHEMAS if s["function"]["name"] in names] == v1


def test_required_params_match_signature():
    for spec in registry.REGISTRY.values():
        sig = inspect.signature(spec.fn)
        names = set(list(sig.parameters)[1:])
        has_kw = any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values())
        assert set(spec.required) <= names or has_kw, spec.name
        assert has_kw or names <= set(spec.params), spec.name


def test_write_tools_set():
    assert tools.WRITE_TOOLS == {n for n in registry.REGISTRY if n.startswith("propose_")}
    assert len(tools.WRITE_TOOLS) == 9


@pytest.fixture
def restore_registry():
    saved = dict(registry.REGISTRY)
    yield
    registry.REGISTRY.clear()
    registry.REGISTRY.update(saved)


def _raiser(exc):
    def fn(tb):
        raise exc
    return fn


def test_call_error_mapping(restore_registry):
    tb = Toolbox(FakeClient({}), kb=object())
    for name, exc, expected in (
        ("test_validation_error", ValidationError("v"), "VALIDATION"),
        ("test_value_error", ValueError("v"), "VALIDATION"),
        ("test_type_error", TypeError("t"), "BAD_ARGS"),
        ("test_api_error", MsmApiError("a"), "API"),
    ):
        registry.tool(name, "test")(_raiser(exc))
        assert tb.call(name, {})["error"] == expected
    registry.tool("test_auth_error", "test")(_raiser(MsmAuthError("a")))
    with pytest.raises(MsmAuthError):
        tb.call("test_auth_error", {})


def test_unknown_tool():
    assert Toolbox(FakeClient({}), kb=object()).call("nope", {})["error"] == "BAD_ARGS"
