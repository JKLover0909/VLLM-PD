"""015 Task 2: `_propose` trả kèm `_llm` không có `api_chain` (không rò kỹ thuật vào LLM).

`pa.preview()` giữ nguyên cho thẻ xác nhận UI (service.py đọc trực tiếp).
"""
import json

from conftest import MID
from domain.msm.tools.views import tool_message


def test_propose_llm_view_excludes_api_chain(tb):
    out = tb.call("propose_change_status", {"machine_id": MID, "status": "Broken"})
    pa = tb.pending[out["action_id"]]

    # Bản LLM thấy: không có api_chain, không lộ tên API nội bộ
    llm = json.loads(tool_message(out))
    assert "api_chain" not in llm
    assert "MSM_MACHINE_UPDATE" not in tool_message(out)
    assert llm["kind"] == "change_status" and llm["machineId"] == MID
    assert llm["status"] == pa.preview()["status"]

    # Thẻ UI đọc pa.preview() trực tiếp — vẫn còn api_chain
    assert "api_chain" in pa.preview()
    assert out["api_chain"] == pa.preview()["api_chain"]
