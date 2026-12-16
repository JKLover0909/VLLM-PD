from conftest import _tables
from fakes import FakeClient, FakeLLM
from domain.msm.agent import Agent
from domain.msm import guards
from domain.msm.graph.build import build_graph
from domain.msm.graph.state import Ctx, load_tb
from domain.msm.tools import Toolbox


def test_should_nudge_on_machine_creation_without_tool():
    user_text = "thêm máy vào kế hoạch hiệu chuẩn tháng 10/2026"
    answer = "Bạn vui lòng cung cấp các thông tin sau:\n- Mã máy\n- Tên máy"
    linked = []
    # Must return True to force tool execution instead of letting LLM ask for 14 fields in plain text
    assert guards.should_nudge(user_text, answer, linked) is True


def test_should_fallback_create_form():
    assert guards.should_fallback_create_form("thêm một máy") is True
    assert guards.should_fallback_create_form("thêm máy") is True
    assert guards.should_fallback_create_form("tạo thiết bị mới") is True
    assert guards.should_fallback_create_form("quy trình thêm máy là gì") is False
    assert guards.should_fallback_create_form("thêm máy như thế nào") is False
    assert guards.should_fallback_create_form("danh sách máy quá hạn") is False


def test_nudge_message():
    assert guards.nudge_message("thêm một máy") == guards.NUDGE_CREATE
    assert guards.nudge_message("danh sách máy quá hạn") == guards.NUDGE


def test_should_fallback_update_and_calib_predicates():
    assert guards.should_fallback_update_form("sửa máy AGENT-T01", ["AGENT-T01"]) is True
    assert guards.should_fallback_update_form("cập nhật thông tin cho máy AGENT-T01", ["AGENT-T01"]) is True
    assert guards.should_fallback_update_form("lần cập nhật gần nhất của máy AGENT-T01 là khi nào?", ["AGENT-T01"]) is False
    assert guards.should_fallback_update_form("lần cập nhật gần nhất của máy AGENT-T01", ["AGENT-T01"]) is False
    assert guards.should_fallback_update_form("thông tin máy AGENT-T01 sửa lần cuối", ["AGENT-T01"]) is False
    assert guards.should_fallback_update_form("sửa máy", []) is False
    assert guards.should_fallback_update_form("sửa AGENT-T01 và AGENT-T02", ["AGENT-T01", "AGENT-T02"]) is False
    assert guards.should_fallback_update_form("cập nhật kết quả hiệu chuẩn cho máy AGENT-T01", ["AGENT-T01"]) is False

    assert guards.should_fallback_calib_form("bắt đầu hiệu chuẩn máy AGENT-T01", ["AGENT-T01"]) is True
    assert guards.should_fallback_calib_form("hạn hiệu chuẩn của máy AGENT-T01", ["AGENT-T01"]) is False
    assert guards.should_fallback_calib_form("kế hoạch hiệu chuẩn tháng 11 của máy AGENT-T01", ["AGENT-T01"]) is False
    assert guards.should_fallback_calib_form("kết quả hiệu chuẩn của máy AGENT-T01", ["AGENT-T01"]) is False
    assert guards.should_fallback_calib_form("máy AGENT-T01 đã hiệu chuẩn chưa?", ["AGENT-T01"]) is False
    assert guards.should_fallback_calib_form("hiệu chuẩn máy", []) is False
    assert guards.should_fallback_calib_form("hiệu chuẩn AGENT-T01 và AGENT-T02", ["AGENT-T01", "AGENT-T02"]) is False

    # Judge fallback
    assert guards.should_fallback_judge_form("phán định máy AGENT-T01", ["AGENT-T01"]) is True
    assert guards.should_fallback_judge_form("Phán định AGENT-T01 là Đạt", ["AGENT-T01"]) is False
    assert guards.should_fallback_judge_form("phán định máy AGENT-T01 như thế nào?", ["AGENT-T01"]) is False


def test_agent_fallback_update_machine_form():
    ask_text = "Cần các thông tin sau: Mã máy, Tên máy..."
    llm = FakeLLM([
        {"content": ask_text, "tool_calls": []},  # initial chat: no tool
        {"content": "Đã mở form Sửa thông tin thiết bị.", "tool_calls": []},  # after fallback tool execution
    ])
    tb = Toolbox(FakeClient(_tables()))
    agent = Agent(tb, llm=llm)
    out = agent.ask("sửa máy AGENT-T01")
    tools = [c["tool"] for c in out["tool_calls"]]
    assert "prepare_form" in tools
    form_calls = [c for c in out["tool_calls"] if c.get("form")]
    assert len(form_calls) == 1
    assert form_calls[0]["form"]["kind"] == "update_machine"
    assert form_calls[0]["form"]["initial"]["machine_id"] == "AGENT-T01"


def test_graph_fallback_update_machine_form():
    ask_text = "Cần các thông tin sau: Mã máy, Tên máy..."
    llm = FakeLLM([
        {"content": ask_text, "tool_calls": []},  # initial chat: no tool
        {"content": "Đã mở form Sửa thông tin thiết bị.", "tool_calls": []},  # after fallback tool execution
    ])
    tb = Toolbox(FakeClient(_tables()))
    app = build_graph()
    state = app.invoke({"input": {"type": "ask", "text": "sửa máy AGENT-T01"}},
                       config={"configurable": {"thread_id": "test:t2"}},
                       context=Ctx(tb, llm))
    calls = state.get("calls") or []
    tools = [c["tool"] for c in calls]
    assert "prepare_form" in tools
    forms = [c["form"] for c in calls if c.get("form")]
    assert len(forms) == 1
    assert forms[0]["kind"] == "update_machine"
    assert forms[0]["initial"]["machine_id"] == "AGENT-T01"


def test_agent_fallback_prepare_form_when_llm_refuses_tool():
    ask_text = "Cần các thông tin sau: Mã máy, Tên máy..."
    llm = FakeLLM([
        {"content": ask_text, "tool_calls": []},  # initial chat: no tool
        {"content": ask_text, "tool_calls": []},  # after nudge: still no tool
        {"content": "Đã mở form Thêm thiết bị.", "tool_calls": []},  # after fallback tool execution
    ])
    tb = Toolbox(FakeClient(_tables()))
    agent = Agent(tb, llm=llm)
    out = agent.ask("thêm một máy")
    tools = [c["tool"] for c in out["tool_calls"]]
    assert "prepare_form" in tools
    form_calls = [c for c in out["tool_calls"] if c.get("form")]
    assert len(form_calls) == 1
    assert form_calls[0]["form"]["kind"] == "create_machine"


def test_graph_fallback_prepare_form_when_llm_refuses_tool():
    ask_text = "Cần các thông tin sau: Mã máy, Tên máy..."
    llm = FakeLLM([
        {"content": ask_text, "tool_calls": []},  # initial chat: no tool
        {"content": ask_text, "tool_calls": []},  # after nudge: still no tool
        {"content": "Đã mở form Thêm thiết bị.", "tool_calls": []},  # after fallback tool execution
    ])
    tb = Toolbox(FakeClient(_tables()))
    app = build_graph()
    state = app.invoke({"input": {"type": "ask", "text": "thêm một máy"}},
                       config={"configurable": {"thread_id": "test:t1"}},
                       context=Ctx(tb, llm))
    calls = state.get("calls") or []
    tools = [c["tool"] for c in calls]
    assert "prepare_form" in tools
    forms = [c["form"] for c in calls if c.get("form")]
    assert len(forms) == 1
    assert forms[0]["kind"] == "create_machine"


