# SPC Work Tools Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Thêm các tool `spc_*` chỉ đọc vào Work agent để trả lời câu hỏi về số đo, xu hướng, giới hạn, tài nguyên line và trạng thái khoá của SPC MKHC.

**Architecture:** Package mới `src/integrations/spc/` (client, chốt GET, registry tool). `src/api/qa_toolkit.py` đăng ký nó thành một `DomainToolkitSpec` như `abn_*`. Không sửa `agents/agent-platform/`.

**Tech Stack:** Python 3.10, `requests`, pytest; React (một dòng nhãn).

**Spec:** `docs/superpowers/specs/2026-12-23-spc-work-tools-design.md` (đọc kèm `Markdowns/SPC_API.md`).

## Global Constraints

- Chỉ method `GET` tới đúng các đường dẫn mà tool dùng.
- Không đưa mã người dùng, địa chỉ IP, `Note`, `ListNote` cho model. Lọc trường theo danh sách cho phép.
- Một biến cấu hình `QA_SPC_API_URL`, không có giá trị mặc định trong code. Trống thì không đăng ký tool `spc_*`.
- Không lấy USL/LSL/CL từ `SPC_Data`.
- Chỉ số năng lực bằng 0 → `"chưa có giá trị"`. USL, CL, LSL cùng bằng 0 → `"chưa cấu hình"`.
- Line biểu đồ P: trả lời là chưa hỗ trợ, không trả số. Line được hỗ trợ khi `Data_Master.TypeRSMR` thuộc `{"R","S","MR"}`, mọi giá trị khác là chưa hỗ trợ.
- Test chỉ dùng transport giả và dữ liệu bịa; không gọi server thật, không chép số đo thật.
- Không commit, push nếu người dùng chưa yêu cầu (thay cho bước commit là `git diff --check` và `git status`).

## Review Focus

- Tháng không có dữ liệu → `NOT_FOUND`, không được thành "không có vấn đề". (Task 3)
- `line` sai dạng (`"25001"`, số nguyên, `"025001 OR 1"`) → `BAD_ARGS`, không gọi mạng. Khoảng trắng hai đầu được bỏ. (Task 3)
- Dòng đo có `Values` rỗng hoặc null (lưu trước, bổ sung sau) → không tính vào min/max, đếm riêng. (Task 3)
- Tháng có hàng nghìn dòng → kết quả vẫn dưới `MAX_RESULT_CHARS`, `total` vẫn đúng. (Task 3)
- Line không có kết quả đánh giá quy tắc → summary vẫn `VERIFIED`, không thành `NOT_FOUND`. (Task 3)

---

### Task 0: Nhánh và môi trường

- [ ] **Step 1:** `git switch -c feature/spc-work-tools origin/dev` (`dev` đi trước commit đang ghim 4 commit; 4 file chưa track của SPC đi theo).
- [ ] **Step 2: Môi trường test.** `scripts/meibook-python` chỉ chấp nhận `/home/jkl/Code/meiwork/services/meibook`, checkout này ở chỗ khác và chưa có env `meibook-dev`. Cách làm, **cần người dùng đồng ý vì lệch quy tắc repo**: tạo venv ngoài repo, không sửa wrapper.

```bash
python3 -m venv ~/.venvs/meibook-spc
~/.venvs/meibook-spc/bin/pip install -r requirements.txt pytest
```

Nếu `requirements.txt` không cài được trên Python 3.12, dùng conda tạo env Python 3.10 ở `~/.venvs/meibook-spc`. Mọi lệnh test bên dưới viết là `PY -m pytest`, với `PY=~/.venvs/meibook-spc/bin/python`.

- [ ] **Step 3: Baseline.** `PY -m pytest tests/test_qa_toolkit.py tests/test_qa_work_wiring.py -q`. Ghi lại số pass/fail trước khi sửa.

### Task 1: Gọi thử các API chưa kiểm chứng

**Files:** Modify: `Markdowns/SPC_API.md`

Chỉ gọi GET, chỉ ghi tên trường và kiểu, lưu response thô ngoài repo.

- [ ] **Step 1:** Gọi `SPC_Error/CheckMachineLockStatus?machineId=` (mã máy lấy từ `GetAllMachine`), `SPC_Error/GetMachineAndLotBlocks?Dep_Id=` (thử `Process_Id` và mã bộ phận), `SPC_Cpk`, `SPC_DataStatisticsCpk?Month=2026-12`.
- [ ] **Step 2:** Ghi cấu trúc response hoặc lỗi vào `Markdowns/SPC_API.md`.
- [ ] **Step 3: Cổng quyết định, báo người dùng.** API khoá nào không dùng được thì bỏ nhánh tương ứng trong Task 4. Nếu chỉ số năng lực không lấy được ở đâu (mọi giá trị 0), báo lại; `spc_get_line_summary` vẫn trả `"chưa có giá trị"`.

### Task 2: Client và chốt chỉ đọc

**Files:**
- Create: `src/integrations/spc/__init__.py` (chỉ docstring), `src/integrations/spc/client.py`, `src/integrations/spc/readonly.py`
- Test: `tests/test_spc_client.py`

**Interfaces — Produces:**

```python
class SpcError(RuntimeError): ...
class SpcClient:
    def __init__(self, api_url: str, session: requests.Session | None = None, timeout: float = 20.0): ...
    session: requests.Session                              # thuộc tính công khai
    def link_checksheets(self) -> list[dict]
    def main(self, line: str, month: str) -> dict          # FolowType="Month"
    def data(self, line: str, month: str) -> list[dict]    # TypeSearch="Month"; làm phẳng [[...]]
    def x_chart(self, line: str) -> dict
    def apns(self, line: str) -> list[dict]
    def machines(self, line: str) -> list[dict]
    def lots(self, line: str) -> list[dict]
    def machine_lock(self, machine_id: str) -> object
    def blocks(self, department: str) -> object

# readonly.py
SPC_READ_PATHS: frozenset[str]          # đường dẫn đầy đủ /api/v1/spc/... của 9 method trên
def spc_allow(method: str, path: str) -> bool
def readonly_spc_client(api_url: str) -> SpcClient
```

`readonly_spc_client` dùng `agent_core.readonly_session.ReadOnlySession(allow=spc_allow, signin_url="", client_tag="svc-read")`. `agent_core` import được sau khi thêm `agents/agent-platform/agent` vào `sys.path` giống `qa_toolkit.py`; import trong thân hàm.

Response: danh mục và checksheet là `{"code": 200, "message": "ok", "data": [...]}`; `SPC_Data` là `[[...]]`; `SPC_Main`, `SPC_X_Chart` là object. HTTP khác 200, body không phải JSON, `code` khác 200 hoặc sai hình dạng → `SpcError` với thông điệp cố định, không kèm body.

- [ ] **Step 1: Test lỗi trước**

```python
@pytest.mark.parametrize("method,path", [
    ("POST", "/api/v1/spc/SPC_Data"), ("PUT", "/api/v1/spc/SPC_Main"),
    ("DELETE", "/api/v1/spc/SPC_Data"), ("GET", "/api/v1/mms/users"),
    ("GET", "/api/v1/spc/SPC_Excel")])
def test_gate_refuses(method, path):
    assert spc_allow(method, path) is False

def test_session_blocks_post_before_network():
    c = readonly_spc_client("http://spc.invalid")
    with pytest.raises(ReadOnlyViolation):
        c.session.post("http://spc.invalid/api/v1/spc/SPC_Data")

def test_http_200_text_error_is_spc_error():
    client = SpcClient("http://spc.invalid", session=fake(200, "Lỗi kết xuất,null"))
    with pytest.raises(SpcError) as e:
        client.x_chart("025001")
    assert "kết xuất" not in str(e.value)

def test_data_is_flattened():
    client = SpcClient("http://spc.invalid", session=fake(200, [[{"Values": 1.5}]]))
    assert client.data("025001", "2026-12") == [{"Values": 1.5}]
```

Thêm ca `status=500` và `{"code": 500}` cho `apns` → `SpcError`. `fake()` là session giả trong file test, ghi lại URL và params; một test khẳng định `data()` gửi đúng `Category_ID`, `Month`, `TypeSearch="Month"`.

- [ ] **Step 2:** `PY -m pytest tests/test_spc_client.py -q` → FAIL (chưa có module).
- [ ] **Step 3:** Viết `client.py` và `readonly.py` theo interface trên.
- [ ] **Step 4:** Chạy lại → PASS.

### Task 3: Tool đọc

**Files:**
- Create: `src/integrations/spc/tools.py`
- Test: `tests/test_spc_tools.py`

**Interfaces — Consumes:** `SpcClient`, `SpcError` (Task 2).
**Produces:** `TOOLS: dict[str, {"name","description","parameters","fn"}]`; mọi `fn(client, ...) -> dict`; `parameters` là JSON Schema object.

| Tên | Chữ ký | Khoá trả về |
|---|---|---|
| `find_line` | `(client, keyword: str)` | `total`, `lines` (tối đa 20: `line`, `name`, `inspection_item`), `note` |
| `get_line_summary` | `(client, line: str, month: str = "")` | `line`, `month`, `name`, `inspection_item`, `department`, `chart`, `limits`, `capability`, `rule_checks` |
| `get_measurements` | `(client, line: str, month: str = "", lot: str = "")` | `line`, `month`, `total`, `without_value`, `min`, `max`, `rows` (tối đa 30, mới nhất trước) |
| `get_trend` | `(client, line: str)` | `line`, `chart`, `limits`, `points` (`date`, `value`, `order`, `lot`) |
| `get_line_resources` | `(client, line: str)` | `line`, `machines` (`machine_id`, `name`), `apns`, `lots` |

Quy tắc:

- `line`: chuỗi, sau `strip()` khớp `\d{6}`. `month`: `\d{4}-(0[1-9]|1[0-2])`, trống = tháng hiện tại ở `Asia/Ho_Chi_Minh`. Sai → `{"error": "BAD_ARGS"}`.
- `SpcError` → `{"error": "UNAVAILABLE"}`.
- `rows`: chỉ `date`, `run` (`NUMBER_OF_TIMES`), `order` (`InOrder`), `value` (`Values`), `lot`, `machine`, `apn`, `layer`. `date` đổi `dd/MM/yyyy` → `yyyy-MM-dd`, không parse được thì `None`. `lot` khớp chính xác sau `strip()`, lọc trước khi tính `total`.
- `total == 0`: trả `{"line", "month", "total": 0, "rows": []}`.
- `find_line`: so khớp không phân biệt hoa thường và dấu trên `CATEGORY_ID`, `CATEGORY_NAME`, `Inspection_Item`; bỏ trùng theo `CATEGORY_ID`; `note` = `"Chỉ gồm các line có liên kết checksheet."`.
- `get_line_summary`, `get_trend`, `get_measurements` gọi `client.main()` để lấy `TypeRSMR`. Line không hỗ trợ → `{"line", "supported": False, "message": "Chưa hỗ trợ loại biểu đồ của line này."}`, không gọi tiếp.
- `limits`: `usl, cl, lsl` (summary thêm `ucl` = `UCL_Xbar`, `lcl` = `LCL_Xbar`). `capability`: `cpk, cp, cpm, ppk, pp`.
- `rule_checks`: danh sách `{"rule", "result"}` cho mỗi `Warning_*` khác rỗng; bỏ khoá này nếu không có mục nào. Tên quy tắc theo tiền tố (hậu tố `Xbar/R/S/MR` ghi trong ngoặc):

| Tiền tố | `rule` |
|---|---|
| `Warning_1_1` | 1 điểm ngoài giới hạn kiểm soát 3σ |
| `Warning_2_9` | 9 điểm liên tiếp cùng một phía đường trung tâm |
| `Warning_3_6` | 6 điểm liên tiếp tăng hoặc giảm |
| `Warning_4_14` | 14 điểm liên tiếp tăng giảm xen kẽ |
| `Warning_5_2_3` | 2 trong 3 điểm liên tiếp giữa giới hạn và 2σ |
| `Warning_6_4_5` | 4 trong 5 điểm liên tiếp giữa giới hạn và 1σ |
| `Warning_7_15` | 15 điểm liên tiếp trong vùng 1σ |
| `Warning_8_8` | 8 điểm liên tiếp ngoài vùng 1σ |
| `Warning_Excel_0` | Điểm vượt USL/LSL |

- [ ] **Step 1: Test lỗi trước** (client giả `Fake` trả dữ liệu bịa, đếm số lần gọi; dòng đo giả có cả `CreateUserID`, `CreateIP`, `EditUserID`, `EditIP`, `Note` = `"SECRET"`)

```python
def test_no_private_fields_leak():
    for name, args in ALL_CALLS:                       # đủ 5 tool
        out = json.dumps(TOOLS[name]["fn"](client=Fake(), **args))
        assert "SECRET" not in out

def test_measurements_have_no_limits():
    out = call("get_measurements", line="025001", month="2026-12")
    assert not {"usl", "lsl", "cl", "limits"} & set(out)

@pytest.mark.parametrize("line", ["25001", 25001, "025001 OR 1", ""])
def test_bad_line_makes_no_call(line):
    fake = Fake()
    assert TOOLS["get_trend"]["fn"](client=fake, line=line) == {"error": "BAD_ARGS"}
    assert fake.calls == []

def test_p_line_returns_no_numbers():
    out = TOOLS["get_measurements"]["fn"](client=Fake(type_rsmr=""), line="025002")
    assert out["supported"] is False and "rows" not in out and "min" not in out

def test_empty_month():
    out = TOOLS["get_measurements"]["fn"](client=Fake(rows=[]), line="025001", month="2026-01")
    assert out["total"] == 0 and out["rows"] == []

def test_blank_values_excluded():
    out = TOOLS["get_measurements"]["fn"](client=Fake(values=[2.0, "", None, 4.0]), line="025001")
    assert (out["total"], out["without_value"], out["min"], out["max"]) == (4, 2, 2.0, 4.0)

def test_large_month_is_bounded():
    out = TOOLS["get_measurements"]["fn"](client=Fake(values=[1.0] * 5000), line="025001")
    assert out["total"] == 5000 and len(out["rows"]) == 30
    assert len(json.dumps(out, ensure_ascii=False)) < 12000

def test_zero_rules():
    out = call("get_line_summary", line="025001")      # Fake: Cpk..Pp = 0, USL=CL=LSL=0
    assert out["capability"]["cpk"] == "chưa có giá trị"
    assert out["limits"] == "chưa cấu hình"

def test_single_zero_lsl_is_kept():
    out = TOOLS["get_trend"]["fn"](client=Fake(usl=5, cl=2.5, lsl=0), line="025001")
    assert out["limits"]["lsl"] == 0
```

Thêm test cho: lỗi `SpcError` → `UNAVAILABLE`; lọc `lot`; `find_line` không phân biệt dấu; `rule_checks` vắng khi mọi `Warning_*` rỗng.

- [ ] **Step 2:** `PY -m pytest tests/test_spc_tools.py -q` → FAIL.
- [ ] **Step 3:** Viết `tools.py`.
- [ ] **Step 4:** Chạy lại → PASS.

### Task 4: Tool trạng thái khoá (theo cổng ở Task 1)

**Files:** Modify: `src/integrations/spc/tools.py`; Test: `tests/test_spc_tools.py`

**Interfaces — Produces:** `TOOLS["check_lock"]`, `fn(client, machine_id: str = "", department: str = "")`.

- Đúng một trong hai tham số, khớp `[A-Za-z0-9_.-]{1,32}`; ngược lại `BAD_ARGS`.
- Danh sách trường trả về lấy từ cấu trúc đã ghi ở Task 1, bỏ mọi trường người dùng.
- Response không diễn giải được → `UNAVAILABLE`, không bao giờ thành "không bị khoá".

- [ ] **Step 1:** Test: cả hai rỗng và cả hai có giá trị → `BAD_ARGS`; response rỗng/lạ → `UNAVAILABLE`; một ca khoá và một ca không khoá theo cấu trúc thật; không lộ trường người dùng.
- [ ] **Step 2:** Chạy → FAIL. **Step 3:** Viết tool. **Step 4:** Chạy → PASS.

### Task 5: Nối vào Work

**Files:**
- Modify: `src/api/qa_toolkit.py` (thêm `_spc_client_factory`, `SPC_SPEC`, `SPC_TOOLS`, thêm vào `QA_SPECS`)
- Modify: `src/api/work_agent.py` (đoạn quy tắc "Dữ liệu QA" trong system prompt)
- Modify: `frontend/src/chat/useChatStream.js:10` (`if (name?.startsWith("spc_")) return "SPC";`)
- Modify: `.env.docker.example` (`QA_SPC_API_URL=` cạnh `QA_ABNORMAL_*`)
- Test: `tests/test_spc_toolkit.py`

**Interfaces — Consumes:** `TOOLS`, `readonly_spc_client`.

`SPC_SPEC`: `key="spc"`, `prefix="spc_"`, `title="SPC · MKHC"`, `scope_note="Dữ liệu toàn hệ thống từ SPC; không phân quyền theo người dùng Meibook."`, `tools_module="src.integrations.spc.tools"`, `allow` = tên trong `TOOLS`, `env_required=("QA_SPC_API_URL",)`, factory dùng `_get_cached_client(("spc","spc"), (url,), build)` và ném `ValueError("QA_SPC_API_URL must be set and non-blank")` khi trống.

Prompt thêm đúng các ý: `spc_*` là số liệu toàn hệ thống; luôn nêu tháng của dữ liệu; chưa biết mã line thì gọi `spc_find_line`; không tự kết luận đạt/không đạt theo ngưỡng Cpk; không có dữ liệu không có nghĩa là không có vấn đề; không trả lời được về danh sách lỗi và line biểu đồ P.

- [ ] **Step 1: Test lỗi trước**

```python
def test_not_registered_without_url():
    work = FakeWork()
    assert qa_toolkit.register_qa_tools(work, enabled=True, env={}, specs=(qa_toolkit.SPC_SPEC,)) == {}
    assert work.tools == []

def test_registered_tools_are_prefixed_and_strict():
    work = FakeWork()
    backends = qa_toolkit.register_qa_tools(work, enabled=True,
        env={"QA_SPC_API_URL": "http://spc.invalid"}, specs=(qa_toolkit.SPC_SPEC,))
    assert set(backends) == {f"spc_{n}" for n in TOOLS}
    assert all(t.argument_schema["additionalProperties"] is False for t in work.tools)
    assert all(t.guest_allowed is False for t in work.tools)
```

Thêm (mẫu trong `tests/test_qa_toolkit.py`, `monkeypatch` env và factory): backend `spc_get_measurements` với tháng rỗng trả `NOT_FOUND`; client ném lỗi trả `UNAVAILABLE` không lộ chi tiết; summary không có `rule_checks` vẫn `VERIFIED`.

- [ ] **Step 2:** `PY -m pytest tests/test_spc_toolkit.py -q` → FAIL.
- [ ] **Step 3:** Sửa 4 file.
- [ ] **Step 4:** `PY -m pytest tests/test_spc_client.py tests/test_spc_tools.py tests/test_spc_toolkit.py tests/test_qa_toolkit.py tests/test_qa_work_wiring.py tests/test_work_agent.py -q` → mọi test SPC pass, không fail mới so với baseline.
- [ ] **Step 5:** `npm ci --prefix frontend && npm --prefix frontend test` → không fail mới. `git diff --check` → không có output.

### Ngoài kế hoạch (cần riêng)

Chạy thử với model thật cần stack Dev và `.env.docker` (địa chỉ, key model), hiện chưa có ở máy này. Đối chiếu câu trả lời với web SPC làm khi truy cập được.
