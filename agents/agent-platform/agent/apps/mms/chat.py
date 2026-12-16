"""Chat handler used by chainlit_app (one blocking service.ask per turn)."""
from __future__ import annotations

import asyncio

from domain.mms.service import ThreadBusy

MSG_BUSY = "Câu hỏi trước đang được xử lý. Vui lòng đợi trả lời xong rồi gửi tiếp."


async def handle_message(service, thread_id: str, text: str) -> str:
    """Run ``service.ask`` in a worker thread; friendly text when busy."""
    try:
        result = await asyncio.to_thread(service.ask, thread_id, text)
    except ThreadBusy:
        return MSG_BUSY
    if isinstance(result, dict):
        return str(result.get("answer") or "")
    return str(result or "")
