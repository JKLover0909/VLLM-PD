"""Ground một lượt hỏi bằng kết quả `search_docs` đủ tin cậy trước lần gọi LLM đầu tiên."""
from __future__ import annotations

import json
import re

from .. import streaming
from ..client import MsmAuthError
from ..kb import COVERAGE_MIN, confident, log_gate, relevant
from ..tools import ui
from ..tools.read import docs_payload
from ..tools.selection import NAV_INTENT_RE, WRITE_INTENT_RE
from ..tools.views import tool_message
from ..trace import log
from ..guards import ARBITRARY_WORDS, CERT_WRITE, FOLLOWUP_WORDS, digest_intent, has_doc_question, should_fallback_create_form

_MACHINE_MENTION = re.compile(r"\b(?:máy|thiết bị)\s+\S", re.I)

PAGE_HELP_RE = re.compile(
    r"(?:trang|màn\s+hình|ở\s+đây)\s+.*(?:làm\s+gì|chức\s+năng|hướng\s+dẫn|thế\s+nào|như\s+nào|là\s+gì)",
    re.I
)
PAGE_TOPICS = {
    "msm-machine": "machine-list",
    "msm-machine-list": "machine-list",
    "msm-machine-calibration": "machine-detail-calibration",
    "msm-calib-trace-diagram": "trace-diagram-capability",
    "msa-plan": "msa-plan-judgement",
    "msa-machine-list": "msa-machine",
}


def _machine_write_intent(kb_query: str, linked: list[str]) -> bool:
    """Thao tác ghi nhắm vào một máy cụ thể (vd "nhập hiệu chuẩn cho máy May9"): không ground tài liệu.

    Ground tài liệu ở lượt này làm model trả lời quy trình thay vì gọi propose_* (G1 07/11: user 018137
    phải nhận câu "không có quyền" từ tool, không phải hướng dẫn chung từ KB).
    """
    return (bool(linked) or bool(_MACHINE_MENTION.search(kb_query))) \
        and bool(WRITE_INTENT_RE.search(kb_query)) and not has_doc_question(kb_query)


def doc_grounding(tb, kb_query: str, linked: list[str], targets=(), page: str | None = None) -> tuple[list[dict], dict | None, bool]:
    """Trả (messages chèn thêm, bản ghi `calls` hoặc None, doc_grounded)."""
    # 011: "trang này làm gì" trên một màn hình đã biết → ground thẳng topic của trang đó,
    # không qua BM25 và bỏ qua giới hạn targets/linked (EGM B8: máy đang mở không được
    # làm mất hướng dẫn đúng trang người dùng đang đứng).
    is_page_help = bool(PAGE_HELP_RE.search(kb_query)) and (page in PAGE_TOPICS)
    if is_page_help:
        mapped_topic = PAGE_TOPICS[page]
        try:
            injected = tb.kb.topic_chunks(mapped_topic, limit=2)
        except Exception as e:  # noqa: BLE001 — KB lỗi/thiếu trường thì rơi về luồng thường
            log("docs.error", error=str(e)[:200])
            injected = []
        if injected:
            out = docs_payload(injected)
            log_gate("L1", injected, len(injected), len(out["chunks"]), "ground", query=kb_query)
            tc = {"id": "docs0", "type": "function",
                  "function": {"name": "search_docs",
                               "arguments": json.dumps({"query": kb_query, "topic": mapped_topic}, ensure_ascii=False)}}
            msgs = [{"role": "assistant", "content": "", "tool_calls": [tc]},
                    {"role": "tool", "tool_call_id": "docs0", "content": tool_message(out)}]
            rec = {"tool": "search_docs", "args": {"query": kb_query, "topic": mapped_topic},
                   "error": None, "origin": "docs"}
            return msgs, rec, True
    if targets:
        return [], None, False
    # D1 18/11: câu xin bản tin không được ground bằng chunk KB khớp nhầm ("Bản" vs "Bản nháp").
    if digest_intent(kb_query):
        return [], None, False
    if (any(w in kb_query.lower() for w in FOLLOWUP_WORDS) or any(w in kb_query.lower() for w in ARBITRARY_WORDS)) and not has_doc_question(kb_query):
        return [], None, False
    if CERT_WRITE.search(kb_query) or should_fallback_create_form(kb_query) or _machine_write_intent(kb_query, linked) or NAV_INTENT_RE.search(kb_query.strip()) or ui.logout_intent(kb_query) or ui.mark_read_intent(kb_query):
        return [], None, False
    try:
        hits = tb.kb.search(kb_query, k=5)
        if not (confident(hits, COVERAGE_MIN) and relevant(hits[0], kb_query)):
            log_gate("L1", hits, 0, 0, "skip", query=kb_query)
            return [], None, False
        if linked and hits[0]["chat"] != "none":
            log_gate("L1", hits, 0, 0, "skip", query=kb_query)
            return [], None, False
        injected = [hits[0]] + [x for x in hits[1:] if relevant(x, kb_query)]
        out = docs_payload(injected)
        delivered = len(out["chunks"])
        log_gate("L1", hits, len(injected), delivered, "ground", query=kb_query)
        tc = {"id": "docs0", "type": "function",
              "function": {"name": "search_docs", "arguments": json.dumps({"query": kb_query}, ensure_ascii=False)}}
        msgs = [{"role": "assistant", "content": "", "tool_calls": [tc]},
                {"role": "tool", "tool_call_id": "docs0", "content": tool_message(out)}]
        grounded = not linked and (hits[0]["chat"] == "none" or has_doc_question(kb_query))
        rec = {"tool": "search_docs", "args": {"query": kb_query}, "error": None, "origin": "docs"}
        return msgs, rec, grounded
    except (MsmAuthError, streaming.Cancelled):
        raise
    except Exception as e:  # noqa: BLE001 — KB lỗi/thiếu trường không được làm hỏng lượt hỏi
        log("docs.error", error=str(e)[:200])
        return [], None, False
