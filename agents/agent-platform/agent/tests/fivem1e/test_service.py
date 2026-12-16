import json

import pytest
from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e.service import Fivem1eService, ThreadBusy
from fivem1e_fakes import FakeClient, ScriptedLLM


def tool_call(name: str, args: dict) -> dict:
    return {
        "id": f"call_{name}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


def test_ask_executes_tool_and_returns_grounded_answer():
    llm = ScriptedLLM([
        {"content": "", "tool_calls": [tool_call("search_reports", {"keyword": "HB-C04-2512-01"})]},
        {"content": "Tìm thấy 1 báo cáo PCB_5M1E_20251216_0119.", "tool_calls": []},
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    out = svc.ask(FakeClient(), "u:1", "Tìm báo cáo HB-C04-2512-01")

    assert out["answer"] == "Tìm thấy 1 báo cáo PCB_5M1E_20251216_0119."
    assert out["tool_calls"][0]["tool"] == "search_reports"
    assert out["steps"] == ["Tra cứu báo cáo 5M1E"]
    assert len(llm.calls) == 2


def test_guard_forces_a_tool_call_when_model_answers_without_data():
    llm = ScriptedLLM([
        {"content": "Tôi không biết.", "tool_calls": []},
        {"content": "", "tool_calls": [tool_call("count_reports", {"group_by": "rank"})]},
        {"content": "Có 2 báo cáo hạng A và 2 báo cáo hạng B.", "tool_calls": []},
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    out = svc.ask(FakeClient(), "u:1", "Báo cáo nào đang chậm tiến độ?")

    assert out["tool_calls"][0]["tool"] == "count_reports"
    assert out["answer"].startswith("Có 2 báo cáo")
    assert len(llm.calls) == 3

    retry_messages = llm.calls[1]["messages"]
    assert [message["role"] for message in retry_messages] == ["system", "user", "user"]
    assert "HỆ THỐNG" in retry_messages[-1]["content"]
    assert "HỆ THỐNG" not in retry_messages[0]["content"]
    assert "HỆ THỐNG" not in llm.calls[0]["messages"][0]["content"]


def test_ask_stream_emits_answer_and_done():
    llm = ScriptedLLM([
        {"content": "", "tool_calls": [tool_call("search_reports", {"keyword": ""})]},
        {"content": "Có 4 báo cáo.", "tool_calls": []},
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    events = list(svc.ask_stream(FakeClient(), "u:stream", "Cho xem báo cáo"))

    assert not [e for e in events if e.get("type") == "error"]
    answers = [e for e in events if e.get("type") == "answer"]
    assert answers[-1]["text"] == "Có 4 báo cáo."
    assert len([e for e in events if e.get("type") == "done"]) == 1


def test_thread_busy_when_same_thread_is_running():
    svc = Fivem1eService(llm=ScriptedLLM([{"content": "ok", "tool_calls": []}]))
    svc._lock("u:1").acquire()
    try:
        with pytest.raises(ThreadBusy):
            svc.ask(FakeClient(), "u:1", "Xin chào")
    finally:
        svc._lock("u:1").release()


def test_history_is_passed_to_the_next_turn():
    llm = ScriptedLLM([
        {"content": "Chào bạn.", "tool_calls": []},
        {"content": "Tôi vẫn ổn.", "tool_calls": []},
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    svc.ask(FakeClient(), "u:1", "Xin chào")
    svc.ask(FakeClient(), "u:1", "Bạn khỏe không")

    second_turn = llm.calls[1]["messages"]
    assert [message["role"] for message in second_turn] == [
        "system", "user", "assistant", "user",
    ]
    assert second_turn[1]["content"] == "Xin chào"
    assert second_turn[2]["content"] == "Chào bạn."
    assert second_turn[3]["content"] == "Bạn khỏe không"


def test_threads_do_not_share_history():
    llm = ScriptedLLM([
        {"content": "Chào A.", "tool_calls": []},
        {"content": "Chào B.", "tool_calls": []},
        {"content": "Vẫn ổn.", "tool_calls": []},
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    svc.ask(FakeClient(), "u:thread-a", "Xin chào")
    svc.ask(FakeClient(), "u:thread-b", "Xin chào")
    svc.ask(FakeClient(), "u:thread-a", "Bạn khỏe không")

    third_turn = llm.calls[2]["messages"]
    assert third_turn[1]["content"] == "Xin chào"
    assert third_turn[2]["content"] == "Chào A."
    assert "Chào B." not in [message.get("content") for message in third_turn]


def test_history_survives_a_new_service_instance(tmp_path):
    db_path = tmp_path / "threads.sqlite"
    first_llm = ScriptedLLM([{"content": "Chào bạn.", "tool_calls": []}])
    first = Fivem1eService(llm=first_llm, db_path=db_path)

    first.ask(FakeClient(), "u:1", "Xin chào")

    second_llm = ScriptedLLM([{"content": "Vẫn ổn.", "tool_calls": []}])
    second = Fivem1eService(llm=second_llm, db_path=db_path)

    second.ask(FakeClient(), "u:1", "Bạn khỏe không")

    second_turn = second_llm.calls[0]["messages"]
    assert second_turn[1]["content"] == "Xin chào"
    assert second_turn[2]["content"] == "Chào bạn."


def _forced_guard_tool(question: str) -> str:
    llm = ScriptedLLM([
        {"content": "Tôi không có dữ liệu.", "tool_calls": []},
        {"content": "Đã tra cứu.", "tool_calls": []},
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    out = svc.ask(FakeClient(), "u:guard", question)

    assert len(llm.calls) == 2
    assert out["tool_calls"], "guard phải ép gọi tool khi câu hỏi có mã báo cáo"
    return out["tool_calls"][0]["tool"]


def test_guard_forces_report_detail_for_report_id():
    assert _forced_guard_tool(
        "Chi tiết báo cáo PCB_5M1E_20251216_0119"
    ) == "get_report_detail"


def test_guard_forces_codes_tool_when_asking_codes():
    assert _forced_guard_tool(
        "Mã bộ phận của báo cáo PCB_5M1E_20251216_0119 là gì?"
    ) == "get_report_codes"


def test_guard_forces_timeline_for_date_question():
    assert _forced_guard_tool(
        "Mốc thời gian của báo cáo PCB_5M1E_20251216_0119"
    ) == "get_report_timeline"


def test_guard_forces_similar_tool():
    assert _forced_guard_tool(
        "Tìm báo cáo tương tự PCB_5M1E_20251216_0119"
    ) == "find_similar_report"
