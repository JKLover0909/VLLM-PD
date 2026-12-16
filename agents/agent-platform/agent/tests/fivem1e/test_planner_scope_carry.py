import pytest
from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e import context as cx
from domain.fivem1e import intents
from domain.fivem1e.intents import plan_tool_calls
from domain.fivem1e.service import Fivem1eService
from fivem1e_fakes import FakeClient, ScriptedLLM, tool_call

B01 = {"department": "B01"}
CARRIED_HINT_B01 = ("[Hệ thống: Đã áp dụng phạm vi lượt trước: bộ phận Khoan laser, X-Via / Laser X-Via drilling; "
                    "nêu rõ phạm vi này trong câu trả lời.]")


def _pairs(specs: list[dict]) -> list[tuple[str, dict]]:
    return [(spec["tool"], spec["args"]) for spec in specs]


def _count(**args) -> list[tuple[str, dict]]:
    return [("count_reports", args)]


CARRIED = [
    ("bước nào đang xử lý chậm nhất", B01, _count(group_by="waiting_step", department="B01", waiting=True)),
    ("Bước nào chậm nhất?", B01, _count(group_by="waiting_step", department="B01", waiting=True)),
    ("Bước nào có nhiều báo cáo đang chờ nhất", B01,
     _count(group_by="waiting_step", department="B01", waiting=True)),
    ("Hạng nào có nhiều báo cáo nhất", B01, _count(group_by="rank", department="B01")),
    ("Bước nào có nhiều báo cáo nhất", {"rank": "A", "drbfm": "có"},
     _count(group_by="waiting_step", rank="A", drbfm=True, waiting=True)),
    ("Bộ phận nào có nhiều báo cáo nhất", {"waiting_step": "07"},
     _count(group_by="department", waiting_step="07")),
]

NOT_CARRIED = [
    ("Bước nào có nhiều báo cáo hạng A nhất", B01, _count(group_by="waiting_step", rank="A", waiting=True)),
    ("Bước nào có nhiều báo cáo của bộ phận C04", B01,
     _count(group_by="waiting_step", department="C04", waiting=True)),
    ("bước nào đang xử lý chậm nhất", None, _count(group_by="waiting_step", waiting=True)),
    ("bước nào đang xử lý chậm nhất", {}, _count(group_by="waiting_step", waiting=True)),
    ("Bộ phận nào chờ lâu nhất", None, _count(group_by="department", waiting=True)),
    ("Bộ phận nào có báo cáo bị kẹt lâu nhất", None, _count(group_by="department", waiting=True)),
    ("Liệt kê báo cáo hạng A", B01, [("list_reports", {"rank": "A"})]),
    ("Thống kê báo cáo theo bước đang chờ", B01, _count(group_by="waiting_step")),
]

DOUBT = [
    ("Bộ phận nào có nhiều báo cáo nhất", B01),
    ("Bước nào có nhiều báo cáo nhất", {"waiting_step": "07"}),
    ("Bước nào chậm nhất", {"step_id": "5", "status": "0"}),
    ("Bước nào chờ bao lâu", B01),
    ("Bước nào chậm tiến độ", B01),
    ("Báo cáo nào lâu nhất?", B01),
]


@pytest.mark.parametrize("question,scope,expected", CARRIED)
def test_group_question_carries_previous_scope(question, scope, expected):
    assert _pairs(plan_tool_calls(question, [], scope=scope)) == expected


@pytest.mark.parametrize("question,scope,expected", NOT_CARRIED)
def test_scope_not_carried_when_question_sets_its_own(question, scope, expected):
    assert _pairs(plan_tool_calls(question, [], scope=scope)) == expected


@pytest.mark.parametrize("question,scope", DOUBT)
def test_scope_doubt_routes_nothing(question, scope):
    assert plan_tool_calls(question, [], scope=scope) == []


def test_slow_group_question_routes_waiting_count_in_broad_mode():
    # S9a pinned [] here; S10 D29 (owner Q1) routes it to the honest waiting count.
    assert _pairs(plan_tool_calls("Bộ phận nào đang chờ lâu nhất", [], broad=True)) == _count(
        group_by="department", waiting=True)


def test_second_turn_group_question_routes_with_previous_scope():
    first = {"content": "", "tool_calls": [tool_call("count_reports", {
        "group_by": "waiting_step", "department": "Khoan laser, X-Via / Laser X-Via drilling", "waiting": True})]}
    llm = ScriptedLLM([
        first,
        {"content": "Bộ phận này có 0 báo cáo đang chờ.", "tool_calls": []},
        {"content": "Không có thời điểm bắt đầu chờ; bước 16 có 1 báo cáo đang chờ.", "tool_calls": []},
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    svc.ask(FakeClient(), "u:carry", "Bộ phận Khoan laser, X-Via có báo cáo nào đang kẹt?")
    out = svc.ask(FakeClient(), "u:carry", "bước nào đang xử lý chậm nhất")

    assert [(c["tool"], c["args"]) for c in out["tool_calls"]] == [
        ("count_reports", {"group_by": "waiting_step", "department": "B01", "waiting": True})]
    assert len(llm.calls) == 3
    assert llm.calls[2]["messages"][-3]["content"] == "bước nào đang xử lý chậm nhất\n" + CARRIED_HINT_B01
    assert out["answer"].startswith("Không có thời điểm")


def test_carried_hint_names_department_not_code():
    assert cx.carried_hint(B01) == CARRIED_HINT_B01
    assert cx.carried_hint({"rank": "A", "waiting_step": "07"}) == (
        "[Hệ thống: Đã áp dụng phạm vi lượt trước: hạng A, đang chờ bước 07; "
        "nêu rõ phạm vi này trong câu trả lời.]")


@pytest.mark.parametrize("question,scope,applied", [
    ("bước nào đang xử lý chậm nhất", B01, True),
    ("Hạng nào có nhiều báo cáo nhất", B01, True),
    ("bước nào đang xử lý chậm nhất", None, False),
    ("Bước nào có nhiều báo cáo hạng A nhất", B01, False),
    ("Bộ phận nào có nhiều báo cáo nhất", B01, False),
    ("Liệt kê báo cáo hạng A", B01, False),
])
def test_applies_scope(question, scope, applied):
    assert intents.applies_scope(question, scope) is applied


def test_routed_turn_without_carried_scope_gets_no_hint():
    llm = ScriptedLLM([
        {"content": "", "tool_calls": [tool_call("list_reports", {"department": "B01"})]},
        {"content": "Có 0 báo cáo.", "tool_calls": []},
        {"content": "Bước 16 có 1 báo cáo hạng A đang chờ.", "tool_calls": []},
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    svc.ask(FakeClient(), "u:nohint", "Bộ phận B01 có báo cáo nào?")
    svc.ask(FakeClient(), "u:nohint", "Bước nào có nhiều báo cáo hạng A nhất")

    assert llm.calls[2]["messages"][-3]["content"] == "Bước nào có nhiều báo cáo hạng A nhất"
