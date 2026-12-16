"""Hàm thuần của trang Chainlit — không import chainlit ở tầng module."""
import json
import sys
from pathlib import Path

APPS = Path(__file__).resolve().parents[2] / "apps" / "msm"
if str(APPS) not in sys.path:
    sys.path.insert(0, str(APPS))

import chainlit_ui  # noqa: E402
from domain.msm.client import MsmApiError, MsmAuthError  # noqa: E402

PREVIEW = {
    "action_id": "a1b2c3d4",
    "kind": "change_status",
    "machineId": "AGENT-T01",
    "summary": "Chuyển máy AGENT-T01 sang Broken",
    "api_chain": ["UPDATE MSM_MACHINE_UPDATE_002 — đổi trạng thái",
                  "GET MSM_MACHINE_GET_001 — đọc lại kiểm chứng"],
    "expires_at": "2026-11-04T09:30:00+07:00",
    "status": "CHỜ NGƯỜI DÙNG XÁC NHẬN (agent chưa ghi gì)",
}


def test_card_markdown_no_chuoi_api_plain_steps_expiry():
    out = chainlit_ui.card_markdown(PREVIEW)
    assert "Chuyển máy AGENT-T01 sang Broken" in out
    assert "Chuỗi API" not in out
    assert "đổi trạng thái" in out
    assert "đọc lại kiểm chứng" in out
    assert "Hết hạn lúc 09:30" in out
    assert "MÔI TRƯỜNG THỬ NGHIỆM" in out


def test_steps_from_tool_calls_name_short_args_and_error():
    calls = [
        {"tool": "get_overview", "args": {"limit": 1}, "error": None},
        {"tool": "search", "args": {"blob": "x" * 300}, "error": "boom"},
    ]

    steps = chainlit_ui.steps_from_tool_calls(calls)

    assert [s["name"] for s in steps] == ["Đang xem tổng quan", "search"]   # nhãn qua streaming.step_label (C điền, E dùng)
    assert steps[0]["args"] == '{"limit": 1}'
    assert len(steps[1]["args"]) <= 200
    assert steps[0]["error"] is None and steps[1]["error"] == "boom"

def test_step_error_labels_are_vietnamese():
    assert chainlit_ui.STEP_ERROR == {
        "VALIDATION": "Thiếu hoặc sai dữ liệu", "FORBIDDEN": "Không có quyền",
        "API": "Lỗi hệ thống MSM", "NOT_FOUND": "Không tìm thấy",
        "DUPLICATE": "Bỏ qua (đã gọi)", "BAD_ARGS": "Tham số không hợp lệ"}


def test_starters_have_digest_first_and_six_suggestions():
    items = chainlit_ui.starters()

    assert items[0] == ("Bản tin hôm nay", "/bantin")
    assert len(items) == 7                       # bản tin + 6 câu hỏi gợi ý (R8)
    assert len({message for _, message in items[1:]}) == 6
    assert all(label.strip() and message.strip() for label, message in items)


def test_result_markdown_success_has_steps_and_verification():
    out = chainlit_ui.result_markdown({
        "ok": True,
        "steps": [{"api": "MSM_MACHINE_UPDATE_002", "verb": "update", "ok": True, "why": "đổi trạng thái"}],
        "verification": {"ok": True, "machine": {"machineId": "AGENT-T01", "status": "Broken"}},
    })

    assert "1. đổi trạng thái — OK" in out
    assert "Đọc lại từ MSM" in out and "Broken" in out

def test_result_markdown_step_fallback_to_api_when_no_why():
    out = chainlit_ui.result_markdown({
        "ok": True,
        "steps": [{"api": "MSM_MACHINE_UPDATE_002", "verb": "update", "ok": False}],
    })
    assert "1. Bước thực hiện — FAIL" in out
    assert "MSM_MACHINE_UPDATE_002" not in out


def test_result_markdown_machine_verification_is_a_vietnamese_table():
    out = chainlit_ui.result_markdown({
        "ok": True,
        "verification": {
            "ok": True,
            "machine": {
                "machineId": "AGENT-T01",
                "machineName": "Thước cặp thử nghiệm Agent",
                "model": "CD-15",
                "displayStatus": "Expiring soon",
                "currentDueDate": "2026-12-14",
                "status": "Active",
            },
        },
    })

    assert "Đọc lại từ MSM" in out
    assert "| Mã máy | AGENT-T01 |" in out
    assert "| Tên | Thước cặp thử nghiệm Agent |" in out
    assert "| Trạng thái hiển thị | Expiring soon |" in out
    assert "| Hạn hiện tại | 14/12/2026 |" in out
    assert "| Trạng thái máy | Active |" in out
    assert "Dữ liệu đọc lại khớp" in out
    assert "machineId" not in out and "{" not in out


def test_result_markdown_open_row_verification_and_mismatch():
    out = chainlit_ui.result_markdown({
        "ok": True,
        "verification": {
            "ok": False,
            "openRow": {
                "nextCalibrationHistory": "2027-11-04",
                "calibrationUnit": "JQA",
                "calibrationDate": "2026-11-04",
            },
        },
    })

    assert "Đọc lại từ MSM" in out
    assert "| Hạn chu kỳ mở | 04/11/2027 |" in out
    assert "| Đơn vị HC | JQA |" in out
    assert "| Ngày HC | 04/11/2026 |" in out
    assert "Dữ liệu đọc lại KHÔNG khớp — kiểm tra trên web MSM" in out
    assert "{" not in out


def test_result_markdown_verification_skips_unknown_keys():
    out = chainlit_ui.result_markdown({
        "ok": True,
        "verification": {"ok": True, "machine": {"machineId": "AGENT-T01", "serialNumber": "SN-T01"},
                         "other": {"freeText": "không được in"}},
    })

    assert "| Mã máy | AGENT-T01 |" in out
    assert "serialNumber" not in out and "SN-T01" not in out
    assert "freeText" not in out and "không được in" not in out


def test_result_markdown_error_codes_have_vietnamese_text():
    expired = chainlit_ui.result_markdown({"ok": False, "error": "EXPIRED"})
    changed = chainlit_ui.result_markdown({"ok": False, "error": "CHANGED"})
    stale = chainlit_ui.result_markdown({"ok": False, "error": "STALE", "message": "máy đổi"})
    api = chainlit_ui.result_markdown({"ok": False, "error": "API", "message": "timeout"})
    failed = chainlit_ui.result_markdown({"ok": False, "error": "X", "failed_step": 2})

    assert "hết hạn" in expired.lower()
    assert "thay đổi" in changed.lower() and "chưa ghi" in changed.lower()
    assert "không còn hợp lệ" in stale.lower()
    assert "lỗi tạm thời" in api.lower() and "bấm lại" in api.lower()
    assert "" in failed


def test_validate_upload_accepts_allowed_and_rejects_type_or_size():
    assert chainlit_ui.validate_upload("cert.pdf", "application/pdf", 1024) is None
    assert chainlit_ui.validate_upload("cert.PNG", "application/octet-stream", 1024) is None

    wrong = chainlit_ui.validate_upload("cert.docx", "application/msword", 1024)
    assert wrong and "PDF" in wrong and "PNG" in wrong

    too_big = chainlit_ui.validate_upload("cert.pdf", "application/pdf", 20 * 1024 * 1024 + 1)
    assert too_big and "20 MB" in too_big


def _leaf_keys(d: dict, prefix: str = "") -> set[str]:
    keys: set[str] = set()
    for k, v in d.items():
        if isinstance(v, dict):
            keys |= _leaf_keys(v, f"{prefix}{k}.")
        else:
            keys.add(prefix + k)
    return keys


def test_vi_vn_translation_keys_match_en_us():
    import importlib.util

    spec = importlib.util.find_spec("chainlit")   # locate package without importing it
    pkg_root = Path(next(iter(spec.submodule_search_locations)))
    en = json.loads((pkg_root / "translations" / "en-US.json").read_text(encoding="utf-8"))
    vi = json.loads((APPS / ".chainlit" / "translations" / "vi-VN.json")
                    .read_text(encoding="utf-8"))

    assert _leaf_keys(vi) == _leaf_keys(en)
    assert len(_leaf_keys(vi)) > 0


def test_chainlit_config_sets_vietnamese_language():
    import tomllib

    cfg = tomllib.loads((APPS / ".chainlit" / "config.toml").read_text(encoding="utf-8"))
    assert cfg["UI"]["language"] == "vi-VN"


def test_chainlit_config_disables_edit_message():
    import tomllib

    cfg = tomllib.loads((APPS / ".chainlit" / "config.toml").read_text(encoding="utf-8"))
    assert cfg["features"]["edit_message"] is False


def test_expiry_text_shows_time_and_date():
    out = chainlit_ui.card_markdown(PREVIEW)   # expires_at = 2026-11-04T09:30+07:00

    assert "Hết hạn lúc 09:30 ngày 04/11" in out


def test_msm_error_text_groups_by_http_code():
    session = chainlit_ui.msm_error_text(MsmAuthError("verify token HTTP 401"))
    session_plain = chainlit_ui.msm_error_text(MsmApiError("MSM_MACHINE_GET_001 HTTP 401: x"))
    not_found = chainlit_ui.msm_error_text(MsmApiError("MSM_MACHINE_GET_001 HTTP 404: x"))
    bad_400 = chainlit_ui.msm_error_text(MsmApiError("HTTP 400: thiếu trường"))
    bad_422 = chainlit_ui.msm_error_text(MsmApiError("HTTP 422: không hợp lệ"))
    server = chainlit_ui.msm_error_text(MsmApiError("MSM_MACHINE_GET_001 HTTP 500: boom"))
    unknown = chainlit_ui.msm_error_text(MsmApiError("không có mã HTTP trong câu này"))

    assert "Phiên MSM" in session and "đăng nhập lại" in session
    assert session_plain == session          # 401 luôn thuộc nhóm phiên
    assert "404" in not_found and "Không tìm thấy" in not_found
    assert bad_400.startswith("MSM từ chối dữ liệu gửi đi") and "400" in bad_400
    assert bad_422.startswith("MSM từ chối dữ liệu gửi đi") and "422" in bad_422
    assert "lỗi tạm thời" in server and server == unknown


def test_next_suggestions_after_machine_detail():
    out = {"pending": [],
           "tool_calls": [{"tool": "get_machine_detail", "args": {"machine_id": "May11"}}]}

    items = chainlit_ui.next_suggestions(out)

    assert len(items) == 2 and all(isinstance(i, tuple) and len(i) == 2 for i in items)
    assert items[0][0] == "Nhập hiệu chuẩn cho May11"
    assert items[1][0] == "Xem lịch sử May11"
    assert all(label.strip() and message.strip() for label, message in items)


def test_next_suggestions_after_overdue_search_and_machine_detail_wins():
    overdue = {"pending": [],
               "tool_calls": [{"tool": "search_machines",
                               "args": {"display_status": "Overdue"}}]}
    both = {"pending": [],
            "tool_calls": [{"tool": "search_machines", "args": {"display_status": "Overdue"}},
                           {"tool": "get_machine_detail", "args": {"machine_id": "May9"}}]}

    items = chainlit_ui.next_suggestions(overdue)
    items_both = chainlit_ui.next_suggestions(both)

    assert [label for label, _ in items] == ["Việc bị kẹt", "So sánh theo bộ phận"]
    assert items_both[0][0] == "Nhập hiệu chuẩn cho May9"     # luật máy chi tiết ưu tiên


def test_next_suggestions_pending_card_and_default():
    with_card = {"pending": [PREVIEW], "tool_calls": []}
    empty = {}

    assert chainlit_ui.next_suggestions(with_card) == []      # có thẻ chờ → không gợi ý
    assert chainlit_ui.next_suggestions(empty) == [("Bản tin hôm nay", "/bantin")]


def test_steps_from_tool_calls_uses_streaming_step_label(monkeypatch):
    import domain.msm.streaming as streaming

    monkeypatch.setitem(streaming.STEP_LABELS, "search_machines", "Đang tìm máy")

    steps = chainlit_ui.steps_from_tool_calls([{"tool": "search_machines", "args": {}}])

    assert steps[0]["name"] == "Đang tìm máy"
    assert steps[0]["args"] == "{}"


def test_validate_upload_requires_extension_and_mime_to_both_be_valid():
    assert chainlit_ui.validate_upload("evil.exe", "application/pdf", 1024)
    assert chainlit_ui.validate_upload("cert.pdf", "text/plain", 1024)
    assert chainlit_ui.validate_upload("cert.png", "image/png", 1024) is None
    assert chainlit_ui.validate_upload("cert.pdf", "application/octet-stream", 1024) is None
    assert chainlit_ui.validate_upload("cert.png", "", 1024) is None

VIEW = {"kind": "table", "title": "Máy quá hạn", "columns": ["Mã máy", "PIC"],
        "rows": [["May9", "004970"], ["A|B", "x\ny"]], "total": 12, "export_id": "e" * 32}

def test_view_markdown_table_and_total():
    out = chainlit_ui.view_markdown(VIEW)
    assert out.splitlines()[:5] == ["**Máy quá hạn**", "", "| Mã máy | PIC |", "|---|---|",
                                    "| May9 | 004970 |"]
    assert "| A\\|B | x y |" in out
    assert out.endswith("\n\nHiển thị 2/12 dòng — tải CSV để xem đủ.")
    assert chainlit_ui.view_markdown({**VIEW, "export_id": None}).endswith("Hiển thị 2/12 dòng.")

def test_view_markdown_all_rows_shown_and_empty():
    assert "Hiển thị" not in chainlit_ui.view_markdown({**VIEW, "total": 2})
    assert chainlit_ui.view_markdown({**VIEW, "rows": [], "total": 5}) == "**Máy quá hạn**\n\nKhông có dòng nào."
    assert "|  |" in chainlit_ui.view_markdown({**VIEW, "rows": [[None, None]], "total": 1})

def test_view_csv_only_when_file_exists(tmp_path, monkeypatch):
    from domain.msm.insight import export
    f = tmp_path / "x.csv"
    f.write_text("a")
    monkeypatch.setattr(export, "path_for", lambda eid: f if eid == "e" * 32 else None)
    assert chainlit_ui.view_csv(VIEW) == ("may-qua-han.csv", str(f))
    assert chainlit_ui.view_csv({**VIEW, "export_id": None}) is None
    assert chainlit_ui.view_csv({**VIEW, "title": "!!"})[0] == "bang.csv"

def test_stream_error_text_codes():
    t = chainlit_ui.stream_error_text
    assert t({"code": "CANCELLED"}) == chainlit_ui.STOPPED
    assert "LLM quá tải" in t({"code": "LLM_BUSY"})
    assert "đăng nhập lại" in t({"code": "MSM_AUTH"})
    assert t({"code": "MSM_API", "message": "HTTP 404 x"}) == chainlit_ui.msm_error_text(MsmApiError("HTTP 404 x"))
    assert t({"code": "INTERNAL"}) == "Lỗi hệ thống, vui lòng thử lại."

def test_fallback_answer_no_api_leak():
    from domain.msm.graph.nodes import _fallback_answer
    res = {
        "ok": False,
        "failed_step": 1,
        "steps": [{"api": "MSM_MACHINE_UPDATE_002", "ok": False}],
    }
    ans = _fallback_answer(res)
    assert ans == "Thao tác thất bại ở bước 1."
    assert "MSM_MACHINE" not in ans

