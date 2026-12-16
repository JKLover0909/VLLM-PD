"""Safety contracts: pending action alias, fingerprinting, guardrails and tool registry."""
from agent_core.safety import (ActionStep, NoOpGuardRail, PendingAction, compute_fingerprint,
                               expires_at)
from agent_core.tools import FormProps, ToolRegistry, ToolResult


def _action(**over):
    payload = {"api_key": "x", "volatile": 1}
    fields = {
        "kind": "update",
        "entity_id": "E-1",
        "summary": "Update entity",
        "steps": [ActionStep("API_UPDATE", "update", payload, "because")],
        "verify": None,
    }
    fields.update(over)
    return PendingAction(**fields)


def test_pending_action_entity_and_legacy_alias():
    action = _action()
    assert action.entity_id == "E-1"
    assert action.machine_id == "E-1"

    action.machine_id = "E-2"
    assert action.entity_id == "E-2"
    assert action.machine_id == "E-2"
    assert action.id and action.created


def test_fingerprint_copies_payload_without_volatile_keys():
    action = _action()

    assert compute_fingerprint(action) == [("API_UPDATE", "update", {"api_key": "x", "volatile": 1})]
    assert compute_fingerprint(action, {"volatile"}) == [("API_UPDATE", "update", {"api_key": "x"})]
    # The original payload is left untouched.
    assert action.steps[0].payload == {"api_key": "x", "volatile": 1}


def test_expires_at_uses_ttl():
    action = _action(created="2026-11-06T10:00:00")
    assert expires_at(action.created, 30) == "2026-11-06T10:30:00"


def test_default_guardrail_is_passive():
    guard = NoOpGuardRail()
    assert guard.check_turn_guard("delete everything", {}) is None
    assert guard.should_nudge({}) is None
    assert guard.is_action_intent("delete everything") is False


def test_registry_decorator_infers_kind_and_builds_schemas():
    registry = ToolRegistry()

    @registry.tool("get_item", "Read one item", params={"id": {"type": "string"}}, required=["id"])
    def get_item(toolbox, **args):
        return args

    @registry.tool("propose_item", "Prepare an item change")
    def propose_item(toolbox, **args):
        return args

    assert registry["get_item"].kind == "read"
    assert registry["propose_item"].kind == "write"
    assert registry.names() == ["get_item", "propose_item"]

    schemas = registry.schemas(kinds=("read",))
    assert len(schemas) == 1
    assert schemas[0]["function"]["name"] == "get_item"
    assert schemas[0]["function"]["parameters"]["required"] == ["id"]


def test_registry_order_guard():
    registry = ToolRegistry()

    @registry.tool("read_a", "A")
    def read_a(toolbox, **args):
        return args

    registry.set_order(["read_a"])
    assert registry.names() == ["read_a"]

    @registry.tool("read_b", "B")
    def read_b(toolbox, **args):
        return args

    try:
        registry.names()
    except AssertionError as exc:
        assert "read_b" in str(exc)
    else:
        raise AssertionError("registry order must reject unlisted tools")


def test_tool_result_and_form_props_serialise():
    assert ToolResult(data={"ok": 1}).to_dict()["ok"] is True
    props = FormProps(kind="edit", title="Edit", initial={"id": "E-1"}, action_id="a1")
    assert props.to_dict()["initial"] == {"id": "E-1"}
    assert props.to_dict()["action_id"] == "a1"
