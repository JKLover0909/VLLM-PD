"""D1: digest intent must not be grounded by an unrelated KB chunk, and the harness
must call get_daily_digest itself when the model answers without any tool call.

Eval 2026-11-18: D1 ("Bản tin hôm nay của tôi có gì?") 2/12 lượt model trả lời
"chưa tìm thấy thông tin" vì doc_grounding khớp nhầm chunk "Bản nháp" → grounded=True
→ should_nudge bỏ ép gọi tool.
"""
import json

import pytest

from conftest import MID, _tables
from fakes import FakeClient, StubKB
from test_service import _answer, _service

from domain.msm.guards import digest_intent, digest_tcs
from domain.msm.graph.docs import doc_grounding
from domain.msm.tools import Toolbox

D1_TEXT = "Bản tin hôm nay của tôi có gì?"


def _hit(chat="none", topic="draft-note",
         text="Bản nháp phán định: mở màn hình phán định rồi nhập kết quả."):
    return {"id": topic, "topic": topic, "source": f"topics/{topic}.md", "section": "T > A",
            "text": text, "chat": chat, "url": "/app/msa-plan", "aliases": [],
            "score": 5.0, "coverage": 1.0, "matched": 3}


def _tb(kb):
    return Toolbox(FakeClient(_tables()), kb=kb)


@pytest.mark.parametrize("text", [
    D1_TEXT,
    "bản tin sáng",
    "Bản tin của tôi",
    "bản tin hằng ngày",
    "digest",
    "Digest hôm nay",
])
def test_digest_intent_true(text):
    assert digest_intent(text) is True


@pytest.mark.parametrize("text", [
    "bản nháp phán định",
    "tin nhắn",
    "thông tin máy May11",
    "danh sách máy quá hạn",
])
def test_digest_intent_false(text):
    assert digest_intent(text) is False


def test_digest_tcs_returns_no_arg_tool_call():
    tcs = digest_tcs(D1_TEXT)
    assert len(tcs) == 1
    tc = tcs[0]
    assert tc["type"] == "function"
    assert tc["function"]["name"] == "get_daily_digest"
    assert json.loads(tc["function"]["arguments"]) == {}


def test_digest_tcs_empty_for_other_text():
    assert digest_tcs("thông tin máy May11") == []


def test_doc_grounding_skips_digest_text():
    kb = StubKB([_hit()])
    assert doc_grounding(_tb(kb), D1_TEXT, []) == ([], None, False)
    assert kb.queries == []                       # không được tra KB cho câu xin bản tin


def test_doc_grounding_still_grounds_unrelated_text():
    msgs, rec, grounded = doc_grounding(_tb(StubKB([_hit()])), "Sơ đồ dẫn chuẩn ở đâu", [])
    assert rec is not None and grounded is True


@pytest.mark.parametrize("engine", ["graph", "legacy"])
def test_harness_calls_digest_when_model_ignores_tool(tmp_path, engine):
    no_info = "Tôi chưa tìm thấy thông tin về bản tin hôm nay."
    final = "Bản tin hôm nay: không có máy nào quá hạn."
    script = [_answer(no_info), _answer(final)]

    svc = _service(tmp_path, script, engine=engine)
    client = FakeClient(_tables(), username="admin")
    out = svc.ask(client, f"admin:d1-{engine}", D1_TEXT)

    called = [c["tool"] for c in out["tool_calls"]]
    assert "get_daily_digest" in called
    assert any(c.get("args") == {} for c in out["tool_calls"] if c.get("tool") == "get_daily_digest")
    assert out["answer"] == final
    assert out["pending_ids"] == []
