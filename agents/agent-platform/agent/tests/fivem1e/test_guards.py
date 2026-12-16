from domain.fivem1e import guards

from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e.service import Fivem1eService
from domain.fivem1e.text import fold
from fivem1e_fakes import FakeClient, ScriptedLLM, tool_call


def test_needs_data_for_report_questions():
    for text in (
        "Cho tôi xem báo cáo PCB_5M1E_20251216_0119",
        "Đếm báo cáo theo hạng",
        "Báo cáo HB-C04-2512-01 đang chờ bước nào",
        "Tìm báo cáo có nội dung Hot press",
        "Danh sách báo cáo theo DRBFM",
    ):
        assert guards.needs_data(text), text


def test_small_talk_does_not_need_data():
    for text in ("Xin chào", "Bạn là ai", "Cảm ơn"):
        assert not guards.needs_data(text), text


def test_nudge_names_the_tools():
    text = guards.nudge_text()
    assert "search_reports" in text
    assert "get_report_detail" in text


def test_report_id_detection():
    text = "Xem chi tiết PCB_5M1E_20251216_0119 giúp tôi"
    assert guards.report_id(text) == "PCB_5M1E_20251216_0119"
    assert guards.report_id("Xem báo cáo mới nhất") is None


def test_asks_for_codes():
    assert guards.asks_for_codes("Mã bộ phận của báo cáo này là gì?")
    assert guards.asks_for_codes("Mã loại thay đổi của báo cáo này là gì?")
    assert not guards.asks_for_codes("Loại thay đổi của báo cáo này là gì?")


def test_preferred_tool_for_report_ids():
    rid = "PCB_5M1E_20251216_0119"
    assert guards.preferred_report_tool(f"Mã bộ phận của {rid}") == "get_report_codes"
    assert guards.preferred_report_tool(f"Tìm báo cáo tương tự {rid}") == "find_similar_report"
    assert guards.preferred_report_tool(f"Mốc thời gian của {rid}") == "get_report_timeline"
    assert guards.preferred_report_tool(f"Chi tiết {rid}") == "get_report_detail"


def test_data_claim_regex():
    for text in (
        "Có 3 báo cáo mới đang chờ duyệt.",
        "Báo cáo đang chờ bước 12.",
        "Mã quản lý HB-C04-2512-01.",
        "Báo cáo PCB_5M1E_20260106_0200 đang chờ.",
        "Không có báo cáo nào.",
    ):
        assert guards.DATA_CLAIM.search(fold(text)), text
    for text in (
        "Chào bạn.",
        "Chưa có thông tin về tên bước.",
        "Chưa có tài liệu hướng dẫn thao tác trên web 5M1E.",
        "Tôi chỉ hỗ trợ tra cứu báo cáo 5M1E.",
        "Mã là MÃ-NHỚ-7781.",
        "Tôi không biết.",
    ):
        assert not guards.DATA_CLAIM.search(fold(text)), text


def test_lazy_refusal_regex():
    for text in (
        "Vui lòng cung cấp mã báo cáo để tôi kiểm tra.",
        "Bạn cho tôi biết mã quản lý của báo cáo nhé.",
        "Tôi không thể truy cập dữ liệu báo cáo.",
        "Tôi không có dữ liệu về báo cáo này.",
    ):
        assert guards.LAZY_REFUSAL.search(fold(text)), text
    for text in ("Chào bạn.", "Tôi không có dữ liệu thời tiết.", "Tôi không biết."):
        assert not guards.LAZY_REFUSAL.search(fold(text)), text


def test_guard_action_matrix():
    ga = guards.guard_action
    assert ga("Đếm báo cáo theo hạng", "Có 4 báo cáo.", tools_ran=True, retried=False) == "pass"
    assert ga("Chi tiết PCB_5M1E_20251216_0119", "Không rõ.", tools_ran=False, retried=False) == "force_tool"
    assert ga("Đếm báo cáo theo hạng", "Tôi không biết.", tools_ran=False, retried=False) == "nudge"
    assert ga("Còn gì mới không?", "Có 3 báo cáo mới.", tools_ran=False, retried=False) == "nudge"
    assert ga("Có gì cần tôi xử lý không?", "Vui lòng cung cấp mã báo cáo để tôi kiểm tra.",
              tools_ran=False, retried=False) == "nudge"
    assert ga("Xin chào", "Chào bạn.", tools_ran=False, retried=False) == "pass"
    assert ga("Còn gì mới không?", "Có 5 báo cáo mới.", tools_ran=False, retried=True) == "fallback"
    assert ga("Đếm báo cáo theo hạng", "Tôi không biết.", tools_ran=False, retried=True) == "pass"
    assert ga("Báo cáo đó PCB_5M1E_20260106_0200 hay PCB_5M1E_20260107_0400",
              "Bạn muốn xem báo cáo PCB_5M1E_20260106_0200 hay PCB_5M1E_20260107_0400?",
              tools_ran=False, retried=False, followup_ask=True,
              known_ids=frozenset({"PCB_5M1E_20260106_0200", "PCB_5M1E_20260107_0400"})) == "pass"
    assert not guards.DATA_CLAIM.search(fold(guards.FALLBACK_NO_DATA))


def test_data_claim_nudged_once_then_tool():
    llm = ScriptedLLM([
        {"content": "Có 3 báo cáo mới đang chờ duyệt.", "tool_calls": []},
        {"content": "", "tool_calls": [tool_call("list_reports", {})]},
        {"content": "Danh sách hiện có 4 mục.", "tool_calls": []},
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    out = svc.ask(FakeClient(), "u:claim", "Còn gì mới không?")

    assert len(llm.calls) == 3
    assert out["tool_calls"][0]["tool"] == "list_reports"
    assert out["answer"] == "Danh sách hiện có 4 mục."
    assert "HỆ THỐNG" not in llm.calls[0]["messages"][0]["content"]
    nudged = llm.calls[1]["messages"]
    assert [m["role"] for m in nudged] == ["system", "user", "user"]
    assert "HỆ THỐNG" not in nudged[0]["content"]
    assert nudged[-1]["content"].count("HỆ THỐNG") == 1
    assert sum(m.get("content", "").count("HỆ THỐNG") for m in llm.calls[2]["messages"]) == 1


def test_lazy_refusal_nudged():
    llm = ScriptedLLM([
        {"content": "Vui lòng cung cấp mã báo cáo để tôi kiểm tra.", "tool_calls": []},
        {"content": "", "tool_calls": [tool_call("list_reports", {"waiting_step": "16"})]},
        {"content": "Có 1 báo cáo đang chờ bước 16.", "tool_calls": []},
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    out = svc.ask(FakeClient(), "u:lazy", "Có gì cần tôi xử lý không?")

    assert len(llm.calls) == 3
    assert out["tool_calls"][0]["tool"] == "list_reports"
    assert [m["role"] for m in llm.calls[1]["messages"]] == ["system", "user", "user"]
    assert "HỆ THỐNG" in llm.calls[1]["messages"][-1]["content"]


def test_data_claim_twice_falls_back_without_second_nudge():
    llm = ScriptedLLM([
        {"content": "Có 3 báo cáo mới.", "tool_calls": []},
        {"content": "Có 5 báo cáo mới.", "tool_calls": []},
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    out = svc.ask(FakeClient(), "u:twice", "Còn gì mới không?")

    assert len(llm.calls) == 2
    assert out["answer"] == guards.FALLBACK_NO_DATA
    assert out["tool_calls"] == []


FABRICATED_RANKS = (
    "Tổng số báo cáo: 76. Phân bố theo hạng:\n\n- Hạng A: 12\n- Hạng B: 64"
)


def test_fabricated_rank_counts_are_caught():
    ga = guards.guard_action
    assert ga("Đếm báo cáo theo hạng", FABRICATED_RANKS,
              tools_ran=False, retried=False) == "nudge"
    assert ga("Đếm báo cáo theo hạng", FABRICATED_RANKS,
              tools_ran=False, retried=True) == "fallback"


def test_capability_answer_still_passes():
    ga = guards.guard_action
    for retried in (False, True):
        assert ga(
            "Chào bạn, bạn làm được gì?",
            "Tôi giúp tra cứu báo cáo 5M1E theo mã, bước, bộ phận, hạng.",
            tools_ran=False, retried=retried,
        ) == "pass", retried


def test_answer_after_tool_still_passes():
    assert guards.guard_action("Đếm báo cáo theo hạng", FABRICATED_RANKS,
                               tools_ran=True, retried=False) == "pass"


RECALL_ANSWER = ("Câu đầu tiên bạn hỏi về báo cáo PCB_5M1E_20251216_0119, "
                 "đang chờ bước 17.")


def test_recall_of_known_report_passes():
    assert guards.guard_action(
        "Ở câu đầu tiên tôi hỏi về báo cáo nào, và nó đang chờ bước nào?",
        RECALL_ANSWER,
        tools_ran=False, retried=True,
        known_ids=frozenset({"PCB_5M1E_20251216_0119"}),
    ) == "pass"


def test_recall_of_unknown_report_is_caught():
    ga = guards.guard_action
    assert ga("Ở câu đầu tiên tôi hỏi về báo cáo nào?", RECALL_ANSWER,
              tools_ran=False, retried=True) == "fallback"
    assert ga(
        "Ở câu đầu tiên tôi hỏi về báo cáo nào?",
        "Câu đầu tiên bạn hỏi về báo cáo PCB_5M1E_20251216_9999, đang chờ bước 17.",
        tools_ran=False, retried=True,
        known_ids=frozenset({"PCB_5M1E_20251216_0119"}),
    ) == "fallback"


def test_recall_with_fabricated_counts_is_caught():
    assert guards.guard_action(
        "Ở câu đầu tiên tôi hỏi về báo cáo nào?",
        "Báo cáo PCB_5M1E_20251216_0119. Tổng số báo cáo: 76.",
        tools_ran=False, retried=True,
        known_ids=frozenset({"PCB_5M1E_20251216_0119"}),
    ) != "pass"


def test_recall_branch_skipped_when_question_names_a_report():
    ga = guards.guard_action
    question = "Cho tôi chi tiết báo cáo PCB_5M1E_20251216_0119"
    answer = "Báo cáo PCB_5M1E_20251216_0119 đang chờ bước 3, hạng C."
    assert ga(question, answer, tools_ran=False, retried=False,
              known_ids=frozenset({"PCB_5M1E_20251216_0119"})) == "force_tool"
    assert ga(question, answer, tools_ran=False, retried=True,
              known_ids=frozenset({"PCB_5M1E_20251216_0119"})) == "fallback"
