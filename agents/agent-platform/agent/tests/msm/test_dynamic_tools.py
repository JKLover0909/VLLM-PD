import json

from conftest import MID, _tables
from domain.msm import config
from domain.msm.tools import SCHEMAS, WRITE_TOOLS, Toolbox, registry, selection
from fakes import FakeClient


def test_select_tools_read_only_prunes_write_tools():
    tb = Toolbox(FakeClient(_tables(), username="admin"))
    tools = selection.select_tools("Những máy nào đang quá hạn?", tb, tools_mode="all")
    assert "search_machines" in tools
    assert "search_docs" in tools
    # Zero write tools should be selected on pure read inquiry
    assert set(tools).isdisjoint(WRITE_TOOLS)
    assert len(tools) <= 5


def test_select_tools_token_budget_under_1000():
    tb = Toolbox(FakeClient(_tables(), username="admin"))
    # Test read query
    read_tools = selection.select_tools("Kế hoạch hiệu chuẩn tháng 11", tb)
    read_schemas = [s for s in SCHEMAS if s["function"]["name"] in read_tools]
    assert len(json.dumps(read_schemas, ensure_ascii=False)) <= 3500

    # Test write query with large schema (propose_update_machine)
    write_tools = selection.select_tools("Đổi tên máy AGENT-T01 thành TestNew", tb, linked=["AGENT-T01"])
    write_schemas = [s for s in SCHEMAS if s["function"]["name"] in write_tools]
    # Max 4 tools when large write tool present, staying <= 3500 chars (1000 tokens)
    assert len(write_tools) <= 4
    assert "propose_update_machine" in write_tools
    assert len(json.dumps(write_schemas, ensure_ascii=False)) <= 3500


def test_selected_tools_preserve_canonical_order():
    tb = Toolbox(FakeClient(_tables(), username="admin"))
    tools = selection.select_tools("Tìm người tên Hải và xem kế hoạch hiệu chuẩn", tb)
    indices = [registry.ORDER.index(t) for t in tools]
    assert indices == sorted(indices)


def test_extensibility_with_50_tools(monkeypatch):
    # Mock registry with 20 additional tools
    extra_tools = {}
    for i in range(25):
        extra_tools[f"mock_extra_tool_{i}"] = registry.ToolSpec(
            name=f"mock_extra_tool_{i}",
            description=f"Chức năng mở rộng phụ trợ {i} cho quản lý kho và phế phẩm",
            params={"item_id": {"type": "string"}},
            required=[],
            kind="read",
            fn=lambda tb: None,
        )
    mock_reg = dict(registry.REGISTRY)
    mock_reg.update(extra_tools)
    mock_order = registry.ORDER + tuple(extra_tools.keys())

    monkeypatch.setattr(registry, "REGISTRY", mock_reg)
    monkeypatch.setattr(registry, "ORDER", mock_order)
    monkeypatch.setattr(selection, "_RETRIEVER", None)

    try:
        tb = Toolbox(FakeClient(_tables(), username="admin"))
        tools = selection.select_tools("Tìm kiếm trong kho phụ trợ", tb)
        assert len(tools) <= 5
        # Token budget stays <= 3500 chars (1000 tokens) even with 50 tools in registry
        schemas = [s for s in registry.schemas() if s["function"]["name"] in tools]
        assert len(json.dumps(schemas, ensure_ascii=False)) <= 3500
    finally:
        selection._RETRIEVER = None
