"""Unit tests cho ToolRetriever và Dynamic Tool Selection."""
from __future__ import annotations

import pytest
from agent_core.retrieval.tool_retriever import ToolRetriever
from domain.abnormal.tools.registry import get_llm_tools_schema
from domain.abnormal.tools.selection import select_tools


def test_tool_retriever_tokenization():
    schemas = [
        {
            "type": "function",
            "function": {
                "name": "search_reports",
                "description": "Tìm kiếm danh sách báo cáo bất thường",
                "parameters": {"properties": {"form_id": {"description": "mã báo cáo"}}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "lookup_process",
                "description": "Tra cứu danh mục công đoạn sản xuất",
                "parameters": {"properties": {"keyword": {"description": "tên công đoạn"}}},
            },
        },
    ]
    retriever = ToolRetriever(schemas)
    assert "search_reports" in retriever.names
    assert "lookup_process" in retriever.names

    results = retriever.retrieve("tìm báo cáo", limit=1)
    assert len(results) == 1
    assert results[0] == "search_reports"


def test_select_tools_prioritization():
    # Câu hỏi về mở màn hình phải có navigate_page
    tools = select_tools("mở danh sách thiết bị")
    assert "navigate_page" in tools
    assert "search_reports" in tools
    assert "search_knowledge" in tools

    # Câu hỏi kèm form_id phải có get_report_detail
    tools_form = select_tools("kiểm tra tiến độ form", form_id="Q0202-06-20261027-0007")
    assert "get_report_detail" in tools_form
