# Agent SPC: người dùng có thể hỏi gì

Nguồn: "Hướng dẫn SPC MKHC sử dụng MES" (98 trang), đối chiếu với [SPC_API.md](SPC_API.md).

Danh sách câu hỏi là **đề xuất suy ra từ tài liệu**, chưa phải câu hỏi thu từ người dùng thật.

## Ký hiệu

- ✅ Có API GET phù hợp. Xét theo tên, tham số và một lần gọi thử ở một line, chưa đối chiếu với web.
- ⚠️ Có thể chỉ trả lời được một phần, cần gọi thử để biết.
- ❌ Không thấy API GET nào phù hợp, hoặc API chưa dùng được.

Ví dụ dùng line `025001`, LOT `000834-01-000`, APN `3736-0070` theo tài liệu.

## 1. Số đo và dữ liệu đã nhập (mục 6, 14)

| # | Câu hỏi | Khả năng | API |
|---|---|---|---|
| 1 | Số đo của LOT 000834-01-000 là bao nhiêu? | ✅ | `SPC_Data`, `SPC_Main` |
| 2 | Line 025001 tháng 11 đã nhập những lượt nào? | ✅ | `SPC_Data`, `SPC_Excel` |
| 3 | LOT này đã nhập đủ số đo chưa, còn thiếu điểm nào? | ⚠️ | `SPC_Data` |
| 4 | Line P 025002 hôm nay kiểm bao nhiêu mẫu, lỗi bao nhiêu, tỷ lệ bao nhiêu? | ⚠️ | `SPC_Data` |
| 5 | Ai nhập lượt đo này, lúc nào? | ✅ | `SPC_Data` (trả mã người dùng, không trả tên) |
| 6 | Ai đã sửa số đo này, giá trị cũ là gì? (6.12) | ❌ | |

## 2. Biểu đồ và xu hướng (mục 9, 10, 11)

| # | Câu hỏi | Khả năng | API |
|---|---|---|---|
| 7 | Xu hướng của line 025001 tuần này thế nào? | ✅ | `SPC_X_Chart` |
| 8 | Có điểm nào vượt UCL/LCL hoặc USL/LSL không? | ✅ | Giá trị và giới hạn từ `SPC_X_Chart` hoặc `SPC_Main` |
| 9 | Trung bình và độ phân tán (R, S, MR) của kỳ này? | ⚠️ | `SPC_X_Chart`, `SPC_Main` |
| 10 | Biểu đồ P của line 025002 tháng này ra sao? | ⚠️ | `SPC_Main`, `SPC_Data` |
| 11 | Máy nào đang có kết quả xấu nhất ở line này? | ⚠️ | `SPC_Data` theo từng máy |

## 3. Năng lực công đoạn (mục 8)

| # | Câu hỏi | Khả năng | API |
|---|---|---|---|
| 12 | Cpk tháng 11 của line 025001 là bao nhiêu? | ⚠️ | `SPC_Cpk` chưa dùng được (xem SPC_API.md). `SPC_GetCpCpk` chưa gọi thử |
| 13 | Cpk 12 tháng qua thay đổi thế nào? | ❌ | `SPC_Cpk` chưa dùng được (xem SPC_API.md) |
| 14 | Line nào có Cpk dưới 1.33 trong tháng này? | ✅ | `SPC_DataStatisticsCpk` |
| 15 | Cpm, Pp, Ppk của line này? | ⚠️ | `SPC_Main` có trường `Cpm`, `Pp`, `Ppk` nhưng đều bằng 0 ở line đã thử |

Ngưỡng đạt hay không đạt phải theo tiêu chuẩn của từng hạng mục. Tài liệu (8.1) yêu cầu không tự đặt ngưỡng mới, nên agent không được tự kết luận từ 1.33 hay 1.67.

## 4. Lỗi bất thường và xử lý (mục 7)

| # | Câu hỏi | Khả năng | API |
|---|---|---|---|
| 16 | Hôm nay có lỗi nào ở công đoạn 025? | ⚠️ | `SPC_Main` có danh sách `Error` (rỗng khi thử). `SPC_ExcelError` chưa gọi được |
| 17 | Còn bao nhiêu lỗi chưa xử lý, đang xử lý? | ⚠️ | Như câu 16 |
| 18 | Lỗi này vi phạm quy tắc nào, giá trị bao nhiêu? | ✅ | `GetErrorDataByID`, `GetAllErrorDetails` |
| 19 | Nguyên nhân và đối sách của lỗi này? Đang ở bước nào? | ✅ | `GetStepData`, `GetAllErrorDetails` |
| 20 | Lỗi này đã có báo cáo bất thường chưa? | ✅ | `GetAbnormalLink` |
| 21 | Máy D202-01 có đang bị khoá không? | ✅ | `CheckMachineLockStatus` |
| 22 | LOT, máy nào đang bị chặn? | ❌ | `GetMachineAndLotBlocks` chưa dùng được (xem SPC_API.md) |
| 23 | Ai khoá, mở khoá, lúc nào? (7.9) | ❌ | |
| 24 | Bước này dùng file mẫu nào? (7.12) | ✅ | `GetTemplateFiles` |

## 5. Cấu hình line và liên kết (mục 4, 5, 12, 13)

| # | Câu hỏi | Khả năng | API |
|---|---|---|---|
| 25 | USL, LSL, UCL, CL, LCL hiện hành của line 025001? | ✅ | `SPC_X_Chart` (USL, LSL, CL), `SPC_Main` (thêm UCL, LCL) |
| 26 | Line này đo gì, loại biểu đồ, mấy mẫu một lần? | ✅ | `SPC_Main`: hạng mục, loại biểu đồ |
| 27 | Công đoạn 025 có những line nào? | ❌ | `GetAllLinkChecksheet` chỉ liệt kê line đã liên kết |
| 28 | Line này dùng máy nào, APN nào, LOT nào? | ✅ | Ba API `Get...ByCategory` |
| 29 | Line này liên kết Checksheet nào, máy nào? | ✅ | `GetDetailLinkChecksheet`, `GetFormChecksheet` |
| 30 | Line này đang bật quy tắc cảnh báo nào, có những phiên bản nào? | ⚠️ | `SPC_Main` có các trường `Warning_*`. Không thấy API cho phiên bản |
| 31 | Liên kết Y Parameter của line này? | ❌ | |
| 32 | Ai có quyền xem, duyệt công đoạn này? (mục 3) | ❌ | |

## 6. Câu hỏi cách sử dụng

Trả lời từ tài liệu hướng dẫn, không cần API.

| Câu hỏi | Mục |
|---|---|
| Đăng nhập, đổi ngôn ngữ, đổi mật khẩu thế nào? | 1, 2 |
| Nhập số đo X hoặc P thế nào? Nhập bằng Excel ra sao? | 6 |
| Chưa có kết quả đo thì có lưu trước được không? | 6.14 |
| Vì sao không lưu được, báo thiếu điểm? | 6.13 |
| Tạo line mới, sửa giới hạn, tạo phiên bản thế nào? | 5 |
| Vì sao không xoá được line hoặc hồ sơ lỗi? | 5.13, 7.10 |
| Muốn khoá LOT thì làm gì, ai phê duyệt? | 7.5 đến 7.7 |
| Vì sao chưa thấy Cpk của tháng này? | 8.2 |
| Đã bật liên kết mà chưa thấy dữ liệu về? | 12.3, 13.4 |
| XCL khác CL thế nào? | 5.6 |

## 7. Yêu cầu agent phải từ chối

Agent chỉ đọc. Với các yêu cầu dưới đây, agent không làm mà chỉ cách làm trên web.

- Nhập, sửa, xoá số đo.
- Khoá, mở khoá, phê duyệt LOT hoặc máy.
- Chuyển trạng thái lỗi, tạo báo cáo bất thường.
- Sửa giới hạn, bật hoặc tắt line và liên kết.
- Thêm người dùng, cấp quyền.

Agent cũng không được nói "đã khoá" hay "đã lưu" khi chưa đọc được trạng thái từ API.

## Kết quả gọi thử (23/12/2026, một line)

- `SPC_X_Chart`, `SPC_Main` trả được giới hạn. `SPC_Data` trả giới hạn bằng 0.
- `SPC_Data` trả số đo trong tháng. `Category_ID` chính là mã line.
- `SPC_ExcelError` chưa gọi được, nên **chưa có cách chắc chắn để liệt kê lỗi và lấy ID lỗi** (câu 16 đến 20).
- Các API chi tiết lỗi chưa được thử.

## Việc còn lại

1. Tìm một line đang có lỗi, gọi `SPC_Main` để xem danh sách `Error` có ID lỗi không.
2. Đối chiếu giá trị API với web, nhất là Cpk và số dòng (`SPC_Main` trả 31 dòng, `SPC_Data` trả 52).
3. Hỏi người dùng thật xem họ hay hỏi câu nào, và lấy đáp án đúng để chấm agent.
4. Quyết định về quyền xem: web phân quyền "Xem" theo công đoạn (mục 3.5), còn các API đã thử không yêu cầu đăng nhập. Agent sẽ cho mọi người xem mọi công đoạn nếu không tự lọc.
