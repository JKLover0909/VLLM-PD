# Thiết kế: tool SPC chỉ đọc trong Work agent

Ngày: 2026-12-23. Trạng thái: đã duyệt ngày 2026-12-23.

## Mục đích

Người dùng Meibook hỏi trong chế độ Work về số đo, xu hướng, giới hạn, năng lực công đoạn và trạng thái khoá của hệ thống SPC MKHC, thay vì tự mở web SPC tra từng màn hình.

Tài liệu nền: `Markdowns/SPC_API.md` (27 API GET, cấu trúc response), `Markdowns/SPC_CAU_HOI.md` (câu hỏi dự kiến, suy ra từ hướng dẫn sử dụng).

## Mục tiêu

- Trả lời được: số đo đã nhập trong tháng, xu hướng gần đây, USL/LSL/CL/UCL/LCL, Cpk/Cp/Cpm/Pp/Ppk, hạng mục và quy tắc cảnh báo của line, máy/APN/LOT của line, trạng thái khoá máy và LOT.
- Dùng chung khung `qa_toolkit` như `abn_*`, `f5_*`, `msm_*`.

## Không làm ở bản này

- Danh sách và chi tiết lỗi (chưa có cách đã kiểm chứng để lấy ID lỗi).
- Câu hỏi cách sử dụng web SPC.
- Line biểu đồ P: tool phải trả lời là chưa hỗ trợ, không trả số.
- Phân quyền theo công đoạn.
- Server, giao diện chat hay proxy riêng cho SPC.

## Điều không được xảy ra

- Gọi bất kỳ request nào khác GET tới các đường dẫn đã cho phép.
- Đưa mã người dùng hoặc địa chỉ IP cho model.
- Trình bày giới hạn bằng 0 lấy từ `SPC_Data` như giới hạn thật.
- Tự kết luận đạt/không đạt theo ngưỡng Cpk tự đặt.
- Hiểu "không có dữ liệu" hoặc lỗi API là "không có vấn đề".

## Các cách đã cân nhắc

| Cách | Được | Mất |
|---|---|---|
| **A. Tool trong Work agent** (đã chọn) | Ít code, hỏi kết hợp được với MES và Abnormal | Phụ thuộc prompt chung của Work, không có giao diện riêng |
| B. Agent riêng như Abnormal đầy đủ | Chủ động prompt và giao diện | Khối lượng lớn hơn nhiều (server, UI, proxy, graph) |

Người dùng chọn A ngày 2026-12-23.

## Thiết kế

### Cấu trúc

```text
src/integrations/spc/
  __init__.py     nhẹ
  client.py       gọi API, chuẩn hoá response
  readonly.py     bọc session bằng agent_core.readonly_session
  tools.py        TOOLS registry và các hàm tool
src/api/qa_toolkit.py      thêm SPC_SPEC (prefix "spc_")
src/api/work_agent.py      thêm quy tắc cho spc_* vào system prompt
frontend/src/chat/ChatWorkspace.jsx   nhãn "SPC" cho spc_*
.env.docker.example        QA_SPC_API_URL (để trống)
tests/test_spc_toolkit.py
```

Không đặt code vào `agents/agent-platform/`: đó là bản sao từ repo `msm-agent`, `VENDOR.md` cấm sửa tại chỗ. Chỉ import `ReadOnlySession` từ đó.

### Cấu hình

Chỉ một biến `QA_SPC_API_URL`, không có giá trị mặc định trong code. Trống thì miền SPC không đăng ký tool nào. Vẫn nằm sau cờ `QA_UNIFIED_TOOLS_ENABLED` và `WORK_AGENT_ENABLED`, mặc định tắt. API không yêu cầu đăng nhập nên không có user/password.

### Chốt chỉ đọc

`ReadOnlySession` với danh sách đóng: method `GET` và đúng các đường dẫn mà tool dùng. Không khai báo URL đăng nhập.

### Tool

| Tool | Tham số | API | Trả cho model |
|---|---|---|---|
| `spc_find_line` | `keyword` | `GetAllLinkChecksheet` | Mã line, tên, hạng mục. Chỉ gồm line có liên kết checksheet, và phải nói rõ điều đó |
| `spc_get_line_summary` | `line`, `month` | `SPC_Main` | Hạng mục, loại biểu đồ, giới hạn, chỉ số năng lực, quy tắc cảnh báo |
| `spc_get_measurements` | `line`, `month`, `lot` (tuỳ chọn) | `SPC_Data` | Tổng số dòng, min/max, các dòng gần nhất. Không trả giới hạn |
| `spc_get_trend` | `line` | `SPC_X_Chart` | Các điểm gần đây và USL/LSL/CL |
| `spc_get_line_resources` | `line` | ba API `Get...ByCategory` | Máy, APN, LOT |
| `spc_check_lock` | `machine_id` hoặc `department` | `CheckMachineLockStatus`, `GetMachineAndLotBlocks` | Trạng thái khoá |

Quy ước chung:

- `line` là 6 chữ số, chính là `Category_ID`. `month` dạng `YYYY-MM`, mặc định tháng hiện tại theo giờ Việt Nam. Câu trả lời luôn ghi kỳ dữ liệu.
- Lọc trường theo **danh sách cho phép**, không theo danh sách cấm.
- Không đưa trường chữ tự do (`Note`, `ListNote`) cho model, vì người nhập có thể ghi mã, tên hoặc IP vào đó. *(Người viết tự quyết.)*
- Chỉ số năng lực bằng 0 được trả là "chưa có giá trị", không phải 0. *(Người viết tự quyết.)*
- Giới hạn: nếu USL, CL, LSL cùng bằng 0 thì coi là chưa cấu hình. Một mình LSL bằng 0 là giới hạn hợp lệ. *(Người viết tự quyết.)*
- `SPC_Data` trả ngày `dd/MM/yyyy`, `SPC_X_Chart` trả `yyyy-MM-dd`. Client đổi hết về `yyyy-MM-dd`.
- HTTP khác 200, body không phải JSON (kể cả HTTP 200) hoặc sai cấu trúc đều là lỗi `UNAVAILABLE`.
- `lot` được lọc ở phía Meibook trên kết quả của tháng.

### Kiểm thử

Test dùng transport giả và dữ liệu tự bịa, không gọi server thật, không chép số đo thật. Tối thiểu:

- Chốt chỉ đọc từ chối POST/PUT/DELETE và đường dẫn ngoài danh sách.
- Không trường mã người dùng hay IP nào lọt vào kết quả.
- Thiếu `QA_SPC_API_URL` thì không có tool `spc_*`.
- Body lỗi với HTTP 200 thành `UNAVAILABLE`.
- Kết quả của `spc_get_measurements` không chứa USL/LSL/CL.

## Ràng buộc và điều chưa kiểm chứng

- Mới gọi thử `SPC_Data`, `SPC_X_Chart`, `SPC_Main` trên một line, chưa đối chiếu với web.
- `Cpk`, `Cp`, `Cpm`, `Pp`, `Ppk` từ `SPC_Main` đều bằng 0 ở line đã thử. Phải gọi thử `SPC_Cpk`, `SPC_DataStatisticsCpk` hoặc một line có giá trị trước khi làm phần năng lực. Nếu không lấy được thì bỏ khỏi bản đầu và báo lại.
- `CheckMachineLockStatus` và `GetMachineAndLotBlocks` **chưa gọi thử**. Phải gọi thử trước khi viết `spc_check_lock`. Nếu không dùng được thì bỏ tool này khỏi bản đầu và báo lại.
- `SPC_Main` trả 31 dòng chi tiết trong khi `SPC_Data` trả 52 cho cùng tháng. Chưa rõ lý do, nên số đo chỉ lấy từ `SPC_Data`.
- Dữ liệu là toàn hệ thống, không phân quyền theo người hỏi, giống `abn_*`. Cần người phụ trách SPC đồng ý trước khi bật trên Production.
- Làm trên nhánh tính năng tách từ `dev`. Không commit khi chưa được yêu cầu.

## Để người làm tự quyết

Tên hàm, cách chia file trong `tools/`, số dòng gần nhất trả cho model (trong giới hạn ký tự của `qa_toolkit`), câu chữ trong system prompt.
