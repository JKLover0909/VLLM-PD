from domain.fivem1e.prompts import SYSTEM_PROMPT
from domain.fivem1e.tools import get_llm_tools_schema


def test_prompt_forbids_guessing_unknown_fields():
    assert "lookup_department" in SYSTEM_PROMPT
    assert "lookup_change_type" in SYSTEM_PROMPT
    assert "Chưa có trong danh mục" in SYSTEM_PROMPT
    assert "Người duyệt" in SYSTEM_PROMPT
    assert "Chưa có thông tin" in SYSTEM_PROMPT
    assert "get_report_codes" in SYSTEM_PROMPT
    assert "Pic_Email_Ext" not in SYSTEM_PROMPT
    assert "Dữ liệu API chưa có thông tin" not in SYSTEM_PROMPT


def test_rule13_allows_guide_answers():
    assert "search_guide" in SYSTEM_PROMPT
    assert "Chưa có tài liệu hướng dẫn" not in SYSTEM_PROMPT
    assert "chưa có tài liệu hướng dẫn" not in SYSTEM_PROMPT


def test_prompt_defines_step_statuses():
    for meaning in ("chưa tới", "đang chờ", "đã xong", "bỏ qua"):
        assert meaning in SYSTEM_PROMPT


def test_tool_schema_has_the_read_only_tools():
    names = {item["function"]["name"] for item in get_llm_tools_schema()}
    assert names == {
        "search_reports",
        "get_report_detail",
        "get_report_timeline",
        "list_reports",
        "list_reports_by_step",
        "find_similar_report",
        "count_reports",
        "get_overview",
        "lookup_department",
        "lookup_change_type",
        "get_report_codes",
        "summarize_report",
        "compare_reports",
        "search_guide",
    }


def test_prompt_explains_timeline_and_similarity_limits():
    assert "không có thời điểm từng bước" in SYSTEM_PROMPT
    assert "tương đồng từ khoá" in SYSTEM_PROMPT


def test_prompt_hides_codes_unless_the_user_asks():
    assert "CHỈ hiển thị tên" in SYSTEM_PROMPT
    assert "không hiển thị mã" in SYSTEM_PROMPT
    assert "hỏi rõ về mã" in SYSTEM_PROMPT


def test_count_reports_accepts_vietnamese_group_alias():
    from domain.fivem1e.tools.lookup import count_reports
    from fivem1e_fakes import FakeClient

    out = count_reports(FakeClient(), "hạng")
    assert out["group_by"] == "rank"
    assert {g["value"]: g["count"] for g in out["groups"]} == {"A": 2, "B": 2}


def test_timeline_tool_returns_events():
    from domain.fivem1e.tools.lookup import get_report_timeline
    from fivem1e_fakes import FakeClient

    out = get_report_timeline(FakeClient(), "HB-C04-2512-01")
    assert out["found"] is True
    assert out["report_id"] == "PCB_5M1E_20251216_0119"
    assert out["events"][0]["field"] == "Release_Date"


def test_list_reports_by_step_tool():
    from domain.fivem1e.tools.lookup import list_reports_by_step
    from fivem1e_fakes import FakeClient

    out = list_reports_by_step(FakeClient(), 16)
    assert out["total"] == 1
    assert out["status"] == "1"
    assert out["reports"][0]["report_id"] == "PCB_5M1E_20251216_0119"


def test_find_similar_report_tool_returns_source():
    from domain.fivem1e.tools.lookup import find_similar_report
    from fivem1e_fakes import FakeClient

    out = find_similar_report(FakeClient(), "PCB_5M1E_20251216_0119")
    assert out["found"] is True
    assert out["source"]["report_id"] == "PCB_5M1E_20251216_0119"
    assert "không phải kết luận" in out["note"]


def test_lookup_tools_return_approved_mappings():
    from domain.fivem1e.tools.lookup import lookup_change_type, lookup_department

    departments = lookup_department("Ép")
    assert departments["count"] >= 1
    assert any(row["code"] == "C04" for row in departments["departments"])

    change_types = lookup_change_type("2")
    assert change_types["change_types"][0]["code"] == "2"
    assert change_types["change_types"][0]["name"].startswith("Thiết bị")


def test_get_report_codes_tool():
    from domain.fivem1e.tools.lookup import get_report_codes
    from fivem1e_fakes import FakeClient

    out = get_report_codes(FakeClient(), "PCB_5M1E_20251216_0119")
    assert out["found"] is True
    assert out["department_code"] == "C04"
    assert out["department_name"] == "Ép / Pressing"
    assert out["change_type_code"] == "2"


def test_prompt_rule_15_defines_ket_honestly():
    assert "15. Kết quả các tool web không có thời điểm bắt đầu chờ của từng bước" in SYSTEM_PROMPT
    assert "không gọi các báo cáo đó là bị kẹt" in SYSTEM_PROMPT
