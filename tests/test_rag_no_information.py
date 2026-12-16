"""Regression: the "no information" branch must answer instead of raising."""

import asyncio

import pytest

from src.rag.rag_pipeline import (
    MKAC_NO_INFORMATION_ANSWER,
    RESEARCH_NO_INFORMATION_ANSWER,
    RAGPipeline,
)


def _pipeline(answer_scope: str):
    pipeline = object.__new__(RAGPipeline)

    async def no_mes_route(question, mode):
        return None, None

    pipeline._get_mes_route = no_mes_route
    pipeline._prepare_query_context = lambda *args: ([], [], answer_scope)
    return pipeline


@pytest.mark.parametrize(
    ("mode", "scope", "expected"),
    [
        ("mkac", "general", MKAC_NO_INFORMATION_ANSWER),
        ("research", "research", RESEARCH_NO_INFORMATION_ANSWER),
    ],
)
def test_query_returns_no_information_answer(mode, scope, expected):
    answer, sources, _model, answer_scope = asyncio.run(
        _pipeline(scope).query("s", "Câu hỏi không có trong tài liệu", "auto", mode=mode)
    )

    assert answer == expected
    assert sources == []
    assert answer_scope == scope


@pytest.mark.parametrize(
    ("mode", "scope", "expected"),
    [
        ("mkac", "general", MKAC_NO_INFORMATION_ANSWER),
        ("research", "research", RESEARCH_NO_INFORMATION_ANSWER),
    ],
)
def test_query_stream_returns_no_information_answer(mode, scope, expected):
    async def collect():
        stream, sources, _model, answer_scope = await _pipeline(scope).query_stream(
            "s", "Câu hỏi không có trong tài liệu", "auto", mode=mode
        )
        tokens = [token async for _kind, token in stream]
        return "".join(tokens), sources, answer_scope

    answer, sources, answer_scope = asyncio.run(collect())

    assert answer == expected
    assert sources == []
    assert answer_scope == scope


def test_japanese_research_prompt_uses_japanese_instructions():
    from src.rag.prompts import build_rag_prompt

    ja_messages = build_rag_prompt(
        "作業服の貸与を申請するときに提出する様式ファイル名は何ですか？",
        [],
        mode="research",
    )
    assert "日本語で" in ja_messages[0]["content"]
    assert "必ず日本語で" in ja_messages[-1]["content"]
    assert "Hãy trả lời trực tiếp" not in ja_messages[-1]["content"]

    vi_with_kanji = build_rag_prompt(
        "Quy định về đồng phục 作業服 là gì?",
        [],
        mode="research",
    )
    assert "Hãy trả lời trực tiếp" in vi_with_kanji[-1]["content"]


def test_japanese_research_no_information_answer_is_japanese():
    answer, sources, _model, answer_scope = asyncio.run(
        _pipeline("research").query(
            "s",
            "次回の社員旅行の行き先と参加費の補助金額はいくらですか？",
            "auto",
            mode="research",
        )
    )

    assert sources == []
    assert answer_scope == "research"
    assert "見つかりませんでした" in answer
    assert "Không tìm thấy" not in answer
