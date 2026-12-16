"""006 S3 + 015: two-engine parity replays (feedback 6, feedback 9)."""
import pytest

from conftest import MID, MID2, _machine
from test_context_engines import Session, PLAN, tool, answer


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    from domain.msm import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)


def snap(s, r):
    if s.engine == "legacy":
        extra = {"active_age": s.ag.active_age, "pending_intent": s.ag.pending_intent, "targets": s.ag.last_targets}
    else:
        st = s.graph.get_state(s.cfg).values
        extra = {"active_age": st.get("active_age"), "pending_intent": st.get("pending_intent"),
                 "targets": st.get("targets") or []}
    pend = sorted((s.tb.pending[i].kind, s.tb.pending[i].machine_id) for i in r["pending_ids"] if i in s.tb.pending)
    return {"entities": r["entities"], "active_set": r["active_set"], **extra, "pending": pend,
            "tools": [(c["tool"], c.get("args")) for c in r["calls"]],
            "clarify": [c.get("clarify") for c in r["calls"] if c.get("clarify")],
            "has_docs": any(c["tool"] == "search_docs" for c in r["calls"])}


def test_engine_parity_feedback6_replay():
    script = PLAN + [
        answer("Cả 2 máy do admin phụ trách."),
        tool("w1", "propose_update_machine", machine_id=MID, calibrator="tôi"),
        tool("w2", "propose_update_machine", machine_id=MID2, calibrator="tôi"),
        answer("Đã soạn 2 thao tác."),
    ]
    turns = [
        "kế hoạch hiệu chuẩn tháng 11/2025",
        "2 máy đấy ai quản lý",
        "thêm người hiệu chuẩn là tôi nhé",
        "2 máy đấy luôn",
    ]

    def run_session(engine):
        s = Session(engine, list(script))
        snaps = []
        replies = []
        for t in turns:
            r = s.ask(t)
            snaps.append(snap(s, r))
            replies.append(r)
        return s, snaps, replies

    s_graph, snaps_graph, replies_graph = run_session("graph")
    s_legacy, snaps_legacy, replies_legacy = run_session("legacy")

    assert snaps_graph == snaps_legacy

    for s, snaps, replies in [(s_graph, snaps_graph, replies_graph), (s_legacy, snaps_legacy, replies_legacy)]:
        # Turn 1: "kế hoạch hiệu chuẩn tháng 11/2025"
        assert snaps[0]["active_set"] == [MID, MID2]

        # Turn 2: "2 máy đấy ai quản lý"
        assert snaps[1]["targets"] == []
        assert snaps[1]["pending"] == []
        assert snaps[1]["active_age"] == 0

        # Turn 3: "thêm người hiệu chuẩn là tôi nhé"
        expected_ask = f'Bạn muốn thực hiện cho máy nào: {MID} hay {MID2}? Nói "cả 2" nếu áp dụng cho tất cả.'
        assert replies[2]["answer"] == expected_ask
        assert snaps[2]["pending_intent"] == "thêm người hiệu chuẩn là tôi nhé"

        # Turn 4: "2 máy đấy luôn"
        assert snaps[3]["targets"] == [MID, MID2]
        assert snaps[3]["pending"] == [("update_machine", MID), ("update_machine", MID2)]
        assert snaps[3]["pending_intent"] == ""
        assert s.client.writes == []


TIEN = "MAYcuaTien"


def _add_tien(s):
    s.client.tables["MSM_MACHINE_GET_ALL_MACHINE_ID_001"].append({"machineId": TIEN})
    s.client.tables["MSM_MACHINE_GET_001"].append(
        dict(_machine(machineId=TIEN, machineName="Máy của Tiến"), id="3"))


def _replay(script, turns):
    def run_session(engine):
        s = Session(engine, script)
        _add_tien(s)
        return s, [snap(s, s.ask(t)) for t in turns]

    s_graph, snaps_graph = run_session("graph")
    s_legacy, snaps_legacy = run_session("legacy")
    return [(s_graph, snaps_graph), (s_legacy, snaps_legacy)], snaps_graph == snaps_legacy


def test_feedback_9_3turn_parity():
    """015 F1/F2: capture trên lượt thiếu máy, áp trên lượt sửa, xoá sau khi soạn thành công."""
    p_intent = "đổi tên máy KhanhBeo thành Tiendeptrai"
    script = [
        answer("Tôi chưa tìm thấy máy KhanhBeo. Bạn cho tôi mã máy nhé."),
        tool("w1", "propose_update_machine", machine_id=TIEN, machine_name="Tiendeptrai"),
        answer("Đã soạn thao tác đổi tên máy MAYcuaTien thành Tiendeptrai. Bấm Xác nhận để thực hiện."),
        tool("w2", "propose_update_machine", machine_id=TIEN, machine_name="Tiendeptrai"),
        answer("Đã soạn thao tác đổi tên máy MAYcuaTien thành Tiendeptrai. Bấm Xác nhận để thực hiện."),
    ]
    turns = [p_intent, "nhầm, là máy MAYcuaTien", "đổi tên máy MAYcuaTien thành Tiendeptrai"]

    sessions, equal = _replay(script, turns)
    assert equal

    for s, snaps in sessions:
        # Turn 1: action turn không có máy -> capture intent, chưa có đích
        assert snaps[0]["pending_intent"] == p_intent
        assert snaps[0]["targets"] == [] and snaps[0]["pending"] == []

        # Turn 2: correction turn -> apply_intent (hint mệnh lệnh) + soạn + wipe
        assert snaps[1]["targets"] == [TIEN]
        assert snaps[1]["pending"] == [("update_machine", TIEN)]
        assert snaps[1]["pending_intent"] == ""
        # M5: correction turn phải được cấp tool ghi (không bị select_tools cắt)
        assert any("propose_update_machine" in c["tools"] for c in s.llm.calls)
        assert any("Gọi propose_*" in m["content"]
                   for c in s.llm.calls for m in c["messages"] if m["role"] == "user")

        # Turn 3: rename trực tiếp -> soạn thành công, pending_intent rỗng
        assert snaps[2]["targets"] == []                       # linked nhưng không còn intent để áp
        assert snaps[2]["pending"] == [("update_machine", TIEN)]
        assert snaps[2]["pending_intent"] == ""


def test_failed_write_retains_pending_intent_parity():
    """015 Task 7 review: propose lỗi (pending_ids rỗng) -> giữ intent ở CẢ HAI engine."""
    p_intent = "đổi tên máy KhanhBeo thành Tiendeptrai"
    script = [
        # propose vào mã không tồn tại -> tool trả lỗi, không có action_id -> pending_ids rỗng
        tool("f1", "propose_update_machine", machine_id="MAYKHONGCO", machine_name="Tiendeptrai"),
        answer("Bạn cho tôi mã máy đúng nhé."),
        tool("w1", "propose_update_machine", machine_id=TIEN, machine_name="Tiendeptrai"),
        answer("Đã soạn thao tác đổi tên máy. Bấm Xác nhận để thực hiện."),
    ]
    turns = [p_intent, "nhầm, là máy MAYcuaTien"]

    sessions, equal = _replay(script, turns)
    assert equal

    for s, snaps in sessions:
        # Turn 1: propose bị chặn -> pending_ids rỗng -> không wipe, intent giữ nguyên
        assert snaps[0]["pending_intent"] == p_intent
        assert snaps[0]["pending"] == []

        # Turn 2: intent giữ lại vẫn áp dụng trên lượt sửa và được tiêu thụ khi soạn thành công
        assert snaps[1]["targets"] == [TIEN]
        assert snaps[1]["pending"] == [("update_machine", TIEN)]
        assert snaps[1]["pending_intent"] == ""
