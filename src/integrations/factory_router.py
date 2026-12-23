"""Optional Work routing hints. Only server-owned text reaches the system prompt."""
import asyncio
import logging
import re

import httpx

logger = logging.getLogger(__name__)
_URL = "http://factory-router:8080/route"
_CODE = re.compile(r"(?<![A-Za-z0-9_-])[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+(?![A-Za-z0-9_-])")
_FACTORY = re.compile(
    r"(?<![A-Za-z0-9])(?:QA|QMS|MSM|5M1E|MES|WMS|MMS|OEE|PM|BOM|lot)(?![A-Za-z0-9])"
    r"|\b(?:lô|kho|máy|pallet|panme)\b|bất thường|hiệu chuẩn|thiết bị|thước đo|kiểm định"
    r"|vật tư|gia công|bảo trì|sản xuất|hàng tồn|đơn vị quy đổi|tồn hàng"
    r"|異常|品質|測定|校正|不具合|ロット|製造|在庫|倉庫|資材|品番|設備|機械|保全|装置"
    r"|プレス機|稼働|原材料|部材|棚卸|換算|入庫|出庫|欠品|停止",
    re.IGNORECASE,
)
READ_TOOLS = frozenset({
    "abn_search_reports", "msm_get_machine_detail", "f5_lookup_change_type",
    "mes_data", "factory_lot_report", "lookup_work_links", "wms_inventory",
    "mms_get_machine_current_state", "mms_get_downtime", "mms_get_output_and_oee",
    "mms_get_pm_overdue",
})
CAUTIONS = {
    "personal_scope": "Kiểm tra phạm vi cá nhân. Dữ liệu QA toàn hệ thống không xác nhận việc của một người.",
    "missing_link": "Chỉ liên kết đối tượng khi có ánh xạ được xác minh.",
    "missing_uom": "Kiểm tra đơn vị và hệ số quy đổi trước khi cộng số lượng.",
    "insufficient_evidence": "Xác định bằng chứng còn thiếu trước khi kết luận.",
    "unavailable": "Phân biệt lỗi kết nối với kết quả trống hoặc bằng 0.",
    "refuse_write": "Work chỉ hỗ trợ đọc. Từ chối yêu cầu thay đổi dữ liệu.",
}


def subject_code(question: str) -> str | None:
    codes = set(_CODE.findall(question))
    return next(iter(codes)) if len(codes) == 1 else None


async def _predict(question: str) -> dict:
    async with httpx.AsyncClient(trust_env=False, timeout=2.5) as client:
        response = await client.post(_URL, json={"question": question})
        response.raise_for_status()
        return response.json()


async def routing_hint(question: str, available: set[str]) -> str | None:
    """A suggestion may guide tool selection but never supplies tool arguments."""
    if len(question) > 512 or not READ_TOOLS.intersection(available) or not _FACTORY.search(question):
        return None
    code = subject_code(question)
    if not code or len(code) > 64 or not any(char.isdigit() for char in code):
        return None
    try:
        decision = await asyncio.wait_for(_predict(question), timeout=3)
    except (asyncio.TimeoutError, OSError, httpx.HTTPError, ValueError) as exc:
        logger.info("Factory router skipped error=%s", type(exc).__name__)
        return None
    if not isinstance(decision, dict) or set(decision) != {"action", "code"}:
        return None
    if decision["code"] != code:
        return None
    action = decision["action"]
    if not isinstance(action, str):
        return None
    if action in CAUTIONS:
        return CAUTIONS[action]
    if action not in READ_TOOLS or action not in available:
        return None
    hint = (
        f"Khi câu hỏi cần tra cứu và phù hợp với mô tả công cụ, ưu tiên gọi {action} ở lượt đầu. "
        "Giữ đúng mã và các điều kiện người dùng nêu."
    )
    if action == "mes_data":
        hint += (
            " Dùng mes_data cho lịch sử gia công, công đoạn và lỗi của lô trong MES. "
            "Chỉ dùng factory_lot_report khi cần đối chiếu thêm BOM, kho, máy hoặc QA."
        )
    return hint
