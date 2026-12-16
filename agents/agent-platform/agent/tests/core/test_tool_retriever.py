import pytest
from agent_core.retrieval.tool_retriever import ToolRetriever

SPECS = [
    {"type": "function", "function": {"name": "search_machines", "description": "Tìm kiếm thiết bị đo theo bộ phận, mã, trạng thái", "parameters": {"properties": {"department": {}, "display_status": {}}}}},
    {"type": "function", "function": {"name": "get_machine_detail", "description": "Chi tiết 1 thiết bị đo", "parameters": {"properties": {"machine_id": {}}}}},
    {"type": "function", "function": {"name": "get_calibration_plan", "description": "Kế hoạch hiệu chuẩn tháng", "parameters": {"properties": {"month": {}}}}},
    {"type": "function", "function": {"name": "propose_update_machine", "description": "Sửa thông tin thiết bị đo", "parameters": {"properties": {"machine_id": {}, "machine_name": {}}}}},
]


def test_tool_retriever_snake_case_recall():
    retriever = ToolRetriever(SPECS)
    # Query with plain word "machines" must match "search_machines"
    hits = retriever.retrieve("machines", limit=2)
    assert "search_machines" in hits

    # Query with "calibration" must match "get_calibration_plan"
    hits_calib = retriever.retrieve("kế hoạch calibration", limit=2)
    assert "get_calibration_plan" in hits_calib


def test_tool_retriever_candidate_filtering():
    retriever = ToolRetriever(SPECS)
    # Candidate restrict to read-only tools
    hits = retriever.retrieve("sửa thông tin máy", limit=2, candidates=["search_machines", "get_machine_detail"])
    assert "propose_update_machine" not in hits
    assert len(hits) <= 2


def test_tool_retriever_empty():
    retriever = ToolRetriever([])
    assert retriever.retrieve("test") == []
