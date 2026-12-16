"""Gateways may append data after the completion body; parsing must not reject it."""
from agent_core.llm import parse_completion


def test_ignores_extra_data_after_the_json_body():
    body = '{"choices": [{"message": {"content": "ok"}}]}\n{"extra": 1}'
    assert parse_completion(body)["choices"][0]["message"]["content"] == "ok"


def test_reads_a_plain_body_with_leading_space():
    assert parse_completion('  {"choices": []}') == {"choices": []}
