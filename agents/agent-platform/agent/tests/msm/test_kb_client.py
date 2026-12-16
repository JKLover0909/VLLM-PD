from domain.msm import kb
from domain.msm.client import MsmClient


def test_redact_password_column_and_inline():
    md = ("| ID | User | Mật khẩu | Quyền |\n| :-: | :- | :-: | :-: |\n| 3 | admin | `123456` | Y |\n\n"
          "Mật khẩu: **`Mkac12345`**\nmật khẩu khớp mã băm MD5")
    out = kb.KB.redact(md)
    assert "123456" not in out and "Mkac12345" not in out
    assert "| 3 | admin |***| Y |" in out
    assert "mật khẩu khớp mã băm MD5" in out                 # câu văn thường không bị che


def test_kb_index_has_no_known_test_passwords():
    k = kb.KB()
    text = "\n".join(c["text"] for c in k.chunks)
    assert k.chunks, "KB rỗng — thiếu thư mục reference/msm/website-kb?"
    assert "123456" not in text.replace("123456789", "") and "Mkac12345" not in text


class _Resp:
    status_code = 200

    @staticmethod
    def json():
        return {"data": []}


def _client_capturing(calls):
    c = MsmClient("u", "p")
    c.token = "t"
    c.s.get = lambda url, params=None, timeout=None: calls.append(params) or _Resp()
    return c


def test_direct_apis_get_no_paging_params():
    calls = []
    c = _client_capturing(calls)
    c.get("MSM_MACHINE_CALIB_JUDGE_GET_001", {"machineId": "X"})
    c.get("MSM_MACHINE_GET_001", {"machineId": "X"})
    assert calls[0] == {"machineId": "X"}                    # DIRECT: gửi page/perPage → HTTP 500
    assert calls[1]["page"] == 1 and calls[1]["perPage"] == 999


def test_from_token_never_falls_back_to_configured_password():
    import base64
    import json
    payload = base64.urlsafe_b64encode(json.dumps({"sub": "admin"}).encode()).decode().rstrip("=")
    c = MsmClient.from_token(f"x.{payload}.y")
    assert c.username == "admin" and c.password is None and c.token_only   # lỗ hổng B1, doc 13


def test_kb_search_trace_diagram_capability():
    hits = kb.KB().search("thêm năng lực hiệu chuẩn", k=2)
    assert hits[0]["topic"] == "trace-diagram-capability"
    assert hits[0]["section"].startswith("Sơ đồ dẫn chuẩn & Năng lực hiệu chuẩn")


def test_system_prompt_out_of_scope_msm_instructions():
    from domain.msm.prompts import SYSTEM
    assert "Sơ đồ dẫn chuẩn" in SYSTEM
    assert "Năng lực hiệu chuẩn" in SYSTEM
    assert "KHÔNG phủ nhận" in SYSTEM
    assert "KHÔNG tự xưng là \"Agent\"" in SYSTEM
    assert "Luôn xưng \"tôi\" và gọi \"bạn\"" in SYSTEM
    assert "Menu Quản lý thiết bị" in SYSTEM
    assert "KHÔNG đưa đường dẫn tương đối" in SYSTEM
    assert "192.84.100.67:1210" in SYSTEM

