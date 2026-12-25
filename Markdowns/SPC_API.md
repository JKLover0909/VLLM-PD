# Tài liệu API SPC (chỉ GET)

- Nguồn: [Swagger Platform Service API v1](http://192.86.0.226:100/swagger/index.html?urls.primaryName=Platform+Service+API+v1) (OpenAPI 3.0.1)
- Base URL: `http://192.86.0.226:100`
- Phạm vi: chỉ các API GET. API POST, PUT, DELETE và nhóm `/api/v1/mms/` không được đưa vào.

## Lưu ý khi dùng

- **Mô tả chức năng phần lớn do suy ra từ tên API và tham số.** Swagger hầu như không có mô tả, cần người phụ trách SPC xác nhận.
- Swagger **không khai báo cách xác thực**. Khi gọi thử (23/12/2026), 13 API (nhóm Data, LinkChecksheet, Main, Trend chart) trả dữ liệu **mà không cần đăng nhập**. Gọi thử thêm cùng ngày: `CheckMachineLockStatus` và `SPC_DataStatisticsCpk` cũng trả dữ liệu không cần đăng nhập; `GetMachineAndLotBlocks` và `SPC_Cpk` chưa dùng được (xem từng mục). Các API còn lại chưa được thử, trừ `SPC_ExcelError`.
- Swagger **không khai báo cấu trúc response**. Cấu trúc ghi ở đây lấy từ lần gọi thử, chỉ gồm tên trường và kiểu. Các API danh mục và checksheet có dạng chung `{ "code": int, "message": string, "data": ... }`. `SPC_Data`, `SPC_X_Chart`, `SPC_Main` không theo dạng này. Lỗi có thể trả về với HTTP 200 (xem `SPC_ExcelError`, `GetMachineAndLotBlocks`, lỗi thiếu tham số).
- Swagger không đánh dấu tham số nào là bắt buộc. Thực tế server có thể vẫn yêu cầu.
- Định dạng ngày/tháng và giá trị hợp lệ của tham số chỉ ghi khi Swagger có nêu.

## Danh sách API

| # | Nhóm | Đường dẫn | Chức năng |
|---|---|---|---|
| 1 | CpCpk | `/api/v1/spc/SPC_GetCpCpk` | Chỉ số Cp/Cpk theo category, thời gian, công đoạn, máy, APN |
| 2 | Cpk | `/api/v1/spc/SPC_Cpk` | Cpk của danh sách category |
| 3 | Data | `/api/v1/spc/SPC_Data` | Dữ liệu đo theo điều kiện |
| 4 | Data | `/api/v1/spc/SPC_Data/GetListAPNByCategory` | Danh sách APN của một category |
| 5 | Data | `/api/v1/spc/SPC_Data/GetAllAPN` | Toàn bộ APN |
| 6 | Data | `/api/v1/spc/SPC_Data/GetListMachineByCategory` | Danh sách máy của một category |
| 7 | Data | `/api/v1/spc/SPC_Data/GetAllMachine` | Toàn bộ máy |
| 8 | Data | `/api/v1/spc/SPC_Data/GetListLot` | Danh sách Lot |
| 9 | Data | `/api/v1/spc/SPC_Data/GetListLotByCategory` | Danh sách Lot của một category |
| 10 | Data | `/api/v1/spc/SPC_Data/GetHaveInputData` | Thông tin đã có dữ liệu nhập |
| 11 | DataStatisticsCpk | `/api/v1/spc/SPC_DataStatisticsCpk` | Thống kê Cpk theo tháng |
| 12 | Error | `/api/v1/spc/SPC_Error/GetAbnormalLink` | Liên kết bất thường theo formId |
| 13 | Error | `/api/v1/spc/SPC_Error/GetErrorDataByID` | Chi tiết một lỗi theo ID |
| 14 | Error | `/api/v1/spc/SPC_Error/CheckMachineLockStatus` | Kiểm tra máy có đang bị khoá |
| 15 | Error | `/api/v1/spc/SPC_Error/GetStepData` | Dữ liệu một bước xử lý lỗi |
| 16 | Error | `/api/v1/spc/SPC_Error/GetAllErrorDetails` | Toàn bộ chi tiết của một lỗi |
| 17 | Error | `/api/v1/spc/SPC_Error/DownloadFile` | Tải file đính kèm của lỗi |
| 18 | Error | `/api/v1/spc/SPC_Error/GetTemplateFiles` | Danh sách file mẫu theo bước |
| 19 | Error | `/api/v1/spc/SPC_Error/DownloadTemplateFile` | Tải file mẫu |
| 20 | Error | `/api/v1/spc/SPC_Error/GetMachineAndLotBlocks` | Danh sách máy và Lot bị chặn |
| 21 | Excel | `/api/v1/spc/SPC_Excel` | Dữ liệu xuất Excel theo category và khoảng ngày |
| 22 | ExcelError | `/api/v1/spc/SPC_ExcelError` | Dữ liệu xuất Excel về lỗi theo line và ngày |
| 23 | LinkChecksheet | `/api/v1/spc/SPC_LinkChecksheet/GetDetailLinkChecksheet` | Liên kết checksheet của một category |
| 24 | LinkChecksheet | `/api/v1/spc/SPC_LinkChecksheet/GetAllLinkChecksheet` | Toàn bộ liên kết checksheet |
| 25 | LinkChecksheet | `/api/v1/spc/SPC_LinkChecksheet/GetFormChecksheet` | Form của một checksheet |
| 26 | Main | `/api/v1/spc/SPC_Main` | Dữ liệu màn hình chính SPC |
| 27 | Trend chart | `/api/v1/spc/SPC_X_Chart` | Dữ liệu biểu đồ xu hướng (X chart) |

## Nhóm CpCpk

### 1. GET `/api/v1/spc/SPC_GetCpCpk`

Chỉ số Cp/Cpk theo category, thời gian, công đoạn, máy, APN.

| Tham số (query) | Kiểu | Mặc định | Ghi chú trong Swagger |
|---|---|---|---|
| `Category_ID` | string | — | — |
| `FolowType` | string | — | — |
| `Month` | string | — | — |
| `FromDate25` | string | — | — |
| `Fdate` | string | — | — |
| `Tdate` | string | — | — |
| `ProcessId` | string | — | — |
| `MachineId` | string | — | — |
| `APN` | string | — | — |

**Response:** chưa gọi thử.

## Nhóm Cpk

### 2. GET `/api/v1/spc/SPC_Cpk`

Cpk của danh sách category.

| Tham số (query) | Kiểu | Mặc định | Ghi chú trong Swagger |
|---|---|---|---|
| `Category_IDList` | string | — | — |
| `TimeType` | string | — | — |
| `Year` | string | — | — |
| `FDate` | string | — | — |

**Response:** **chưa dùng được**: gọi thử (23/12/2026) không lấy được dữ liệu lần nào.

- Server bắt buộc cả 4 tham số. Thiếu tham số: HTTP 200, `{ "code": 400, "message": string, "data": { "<tên tham số>": [string] } }`.
- `Category_IDList` gồm 2–3 mã line cách nhau bằng dấu phẩy (cũng thử `;` và có nháy đơn): HTTP 200, mảng rỗng `[]`, không có `code/message/data`.
- `Category_IDList` chỉ một mã line: HTTP 404, `application/problem+json` (`type`, `title`, `status`, `traceId`).
- Đã thử `TimeType` = `Month`, `MONTH`, `M`, `Week`, `Year`, `Day`, `D`, `1`; `FDate` = `yyyy-MM-dd`, `yyyy-MM`, `yyyyMMdd`, `MM/yyyy`, `MM/dd/yyyy`, `MM`; `Year` = `2026` (không thử mọi tổ hợp). Các line đem thử đều có CPK khác 0 trong `SPC_DataStatisticsCpk`. Chưa rõ giá trị tham số đúng, chưa biết cấu trúc phần tử.

## Nhóm Data

### 3. GET `/api/v1/spc/SPC_Data`

Dữ liệu đo theo điều kiện.

| Tham số (query) | Kiểu | Mặc định | Ghi chú trong Swagger |
|---|---|---|---|
| `Category_ID` | string | — | `00101` |
| `Month` | string | — | `2018-12` |
| `TypeSearch` | string | — | `Month,Days` |
| `Date` | string | (rỗng) | — |
| `StartDate` | string | (rỗng) | — |
| `EndDate` | string | (rỗng) | — |
| `Lot_Id` | string | (rỗng) | — |
| `APN` | string | (rỗng) | — |
| `Machine_Id` | string | (rỗng) | — |

**Response:** mảng lồng mảng `[[object, ...]]`, không có `code/message/data`.

Gọi thử với `Category_ID` = mã line 6 chữ số, `Month` = `2026-12`, `TypeSearch` = `Month`.

- `Date` có dạng `dd/MM/yyyy`.
- `Month` có tác dụng: gọi thử một line với hai tháng (23/12/2026), mọi ngày trả về đều thuộc tháng đã yêu cầu.
- `Category_ID` trong response để trống.
- `USL`, `LSL`, `CL` đều bằng 0 ở line đã thử. **Không lấy giới hạn từ API này.**
- Có mã người nhập, người sửa và địa chỉ IP (`CreateUserID`, `CreateIP`, `EditUserID`, `EditIP`). Agent nên lọc bỏ.
- Ý nghĩa của `Error`, `Error_Code`, `WarningLevel` chưa xác minh.

| Trường | Kiểu |
|---|---|
| `Values` | number |
| `Date` | string |
| `Date_db` | string |
| `Category_ID` | string |
| `NUMBER_OF_TIMES` | int |
| `InOrder` | int |
| `Error` | string |
| `Error_Code` | string |
| `WarningLevel` | string |
| `CreateUserID` | string |
| `CreateIP` | string |
| `EditUserID` | string |
| `EditIP` | string |
| `Time_Input` | string |
| `TypeInput` | string |
| `Note` | string |
| `Lot_Id` | string |
| `Machine_Id` | string |
| `Process_Id` | string |
| `Layer` | string |
| `APN` | string |
| `Line_Mode` | string |
| `XbarUCL_S` | int |
| `XbarCL_S` | int |
| `XbarLCL_S` | int |
| `USL` | int |
| `LSL` | int |
| `CL` | int |
| `RUCL_S` | int |
| `RCL_S` | int |
| `RLCL_S` | int |
| `SUCL_S` | int |
| `SCL_S` | int |
| `SLCL_S` | int |
| `MRCL_S` | int |
| `MRUCL_S` | int |
| `MRLCL_S` | int |
| `MuPlus2σ` | int |
| `MuMinus2σ` | int |
| `MuPlus1σ` | int |
| `MuMinus1σ` | int |
| `UpdateNote` | bool |

### 4. GET `/api/v1/spc/SPC_Data/GetListAPNByCategory`

Danh sách APN của một category.

| Tham số (query) | Kiểu | Mặc định | Ghi chú trong Swagger |
|---|---|---|---|
| `Category_ID` | string | — | — |

**Response** (`data`):

Mảng object:

| Trường | Kiểu |
|---|---|
| `Apn` | string |

### 5. GET `/api/v1/spc/SPC_Data/GetAllAPN`

Toàn bộ APN.

Không có tham số.

**Response** (`data`):

Mảng object:

| Trường | Kiểu |
|---|---|
| `Apn` | string |

### 6. GET `/api/v1/spc/SPC_Data/GetListMachineByCategory`

Danh sách máy của một category.

| Tham số (query) | Kiểu | Mặc định | Ghi chú trong Swagger |
|---|---|---|---|
| `Category_ID` | string | — | — |

**Response** (`data`):

Mảng object:

| Trường | Kiểu |
|---|---|
| `Process_Physical_Id` | string |
| `Process_Id` | string |
| `Machine_Id` | string |
| `Machine_Name` | string |
| `FE_STATUS` | string |

### 7. GET `/api/v1/spc/SPC_Data/GetAllMachine`

Toàn bộ máy.

Không có tham số.

**Response** (`data`):

Mảng object:

| Trường | Kiểu |
|---|---|
| `Process_Physical_Id` | string |
| `Process_Id` | string |
| `Machine_Id` | string |
| `Machine_Name` | string |
| `FE_STATUS` | string |

### 8. GET `/api/v1/spc/SPC_Data/GetListLot`

Danh sách Lot.

Không có tham số.

**Response** (`data`):

Mảng object:

| Trường | Kiểu |
|---|---|
| `Lot_Id` | string |
| `Product_Id` | string |
| `APN` | chỉ thấy null |
| `Layer` | chỉ thấy null |
| `Status` | string |

### 9. GET `/api/v1/spc/SPC_Data/GetListLotByCategory`

Danh sách Lot của một category.

| Tham số (query) | Kiểu | Mặc định | Ghi chú trong Swagger |
|---|---|---|---|
| `Category_ID` | string | — | — |

**Response** (`data`):

Mảng object:

| Trường | Kiểu |
|---|---|
| `Lot_Id` | string |
| `Product_Id` | chỉ thấy null |
| `APN` | chỉ thấy null |
| `Layer` | chỉ thấy null |
| `Status` | chỉ thấy null |

### 10. GET `/api/v1/spc/SPC_Data/GetHaveInputData`

Thông tin đã có dữ liệu nhập.

Không có tham số.

**Response** (`data`):

Mảng string.

## Nhóm DataStatisticsCpk

### 11. GET `/api/v1/spc/SPC_DataStatisticsCpk`

Thống kê Cpk theo tháng.

| Tham số (query) | Kiểu | Mặc định | Ghi chú trong Swagger |
|---|---|---|---|
| `Month` | string | — | — |

**Response:** **dùng được**, nhưng là **file Excel** (`.xlsx`, `application/vnd.openxmlformats-officedocument.spreadsheetml.sheet`), không phải JSON. Client phải đọc file.

- `Month` dạng `yyyy-MM`. Đã thử hai tháng liền nhau, giá trị khác nhau.
- Trả toàn bộ line trong một lần (hơn một nghìn dòng), không lọc theo line được. Mất khoảng 14–18 giây mỗi lần, nên hạn chế gọi và cân nhắc cache.
- Một sheet tên `DataStatisticsCpk`, dòng 1 là tiêu đề. Mọi ô dữ liệu lưu dạng chuỗi.

| Cột | Tiêu đề | Nội dung |
|---|---|---|
| A | `Mã công đoạn` | Chuỗi 3 chữ số. Ô gộp theo công đoạn, chỉ dòng đầu nhóm có giá trị |
| B | `Tên công đoạn` | Chuỗi. Ô gộp như cột A |
| C | `Mã line` | Chuỗi 6 chữ số (`Category_ID`), không trùng |
| D | `Tên line` | Chuỗi |
| E | `CP` | Số dạng chuỗi |
| F | `CPK` | Số dạng chuỗi |
| G | `CPM` | Số dạng chuỗi, hoặc `N/A` |
| H | `Phán định CPK` | `Very good / Excellent`, `Good`, `Acceptable`, `Marginal / Needs improvement`, `Poor / Not capable`, `N/A` |
| I | `Phán định CPM` | `Rất tốt (Robust)`, `Tốt`, `Đạt yêu cầu`, `Không đạt`, `N/A` |

- **Lấy được chỉ số năng lực khác 0** (`CP`, `CPK`, `CPM`) ở nhiều line. Không có `Pp`, `Ppk`.
- Ở hai tháng đã thử, `CPK` bằng `0` đi cùng phán định `N/A`; nên coi là chưa có giá trị.
- Line đã thử ở `SPC_Main` (mọi chỉ số bằng 0) lại có `CP`, `CPK`, `CPM` khác 0 trong file này, cùng tháng. Chưa rõ lý do; chưa đối chiếu với web.

Lỗi:

- Thiếu `Month`: HTTP 200, JSON `{ "code": int, "message": string, "data": { "Month": [string] } }`.
- `Month` không phải tháng (đã thử chuỗi chữ): HTTP 404, `application/problem+json`.

## Nhóm Error

### 12. GET `/api/v1/spc/SPC_Error/GetAbnormalLink`

Liên kết bất thường theo formId.

| Tham số (query) | Kiểu | Mặc định | Ghi chú trong Swagger |
|---|---|---|---|
| `formId` | string | — | — |

**Response:** chưa gọi thử.

### 13. GET `/api/v1/spc/SPC_Error/GetErrorDataByID`

Chi tiết một lỗi theo ID.

| Tham số (query) | Kiểu | Mặc định | Ghi chú trong Swagger |
|---|---|---|---|
| `id` | string | — | — |
| `lang` | string | `vi` | — |

**Response:** chưa gọi thử.

### 14. GET `/api/v1/spc/SPC_Error/CheckMachineLockStatus`

Kiểm tra máy có đang bị khoá.

| Tham số (query) | Kiểu | Mặc định | Ghi chú trong Swagger |
|---|---|---|---|
| `machineId` | string | — | — |

**Response** (`data`): **dùng được**, nhưng ý nghĩa giá trị chưa xác minh.

Mảng có một string.

- Máy có trong `GetAllMachine` hoặc `GetListMachineByCategory` (đã thử 2 máy): `["0"]`. Chưa gặp máy đang bị khoá, nên **chưa biết giá trị khi bị khoá**.
- Mã máy không tồn tại: `[""]`, `code` vẫn là 200. Không được hiểu là máy không bị khoá.
- Thiếu `machineId`: HTTP 200, `{ "code": 400, "message": string, "data": { "machineId": [string] } }`.

### 15. GET `/api/v1/spc/SPC_Error/GetStepData`

Dữ liệu một bước xử lý lỗi.

| Tham số (query) | Kiểu | Mặc định | Ghi chú trong Swagger |
|---|---|---|---|
| `errorId` | integer | — | — |
| `step` | integer | — | — |

**Response:** chưa gọi thử.

### 16. GET `/api/v1/spc/SPC_Error/GetAllErrorDetails`

Toàn bộ chi tiết của một lỗi.

| Tham số (query) | Kiểu | Mặc định | Ghi chú trong Swagger |
|---|---|---|---|
| `errorId` | integer | — | — |

**Response:** chưa gọi thử.

### 17. GET `/api/v1/spc/SPC_Error/DownloadFile`

Tải file đính kèm của lỗi.

| Tham số (query) | Kiểu | Mặc định | Ghi chú trong Swagger |
|---|---|---|---|
| `errorId` | integer | — | — |
| `stepId` | integer | — | — |
| `fileName` | string | — | — |

**Response:** chưa gọi thử.

### 18. GET `/api/v1/spc/SPC_Error/GetTemplateFiles`

Danh sách file mẫu theo bước.

| Tham số (query) | Kiểu | Mặc định | Ghi chú trong Swagger |
|---|---|---|---|
| `step` | integer | — | — |

**Response:** chưa gọi thử.

### 19. GET `/api/v1/spc/SPC_Error/DownloadTemplateFile`

Tải file mẫu.

| Tham số (query) | Kiểu | Mặc định | Ghi chú trong Swagger |
|---|---|---|---|
| `step` | integer | — | — |
| `fileName` | string | — | — |

**Response:** chưa gọi thử.

### 20. GET `/api/v1/spc/SPC_Error/GetMachineAndLotBlocks`

Danh sách máy và Lot bị chặn.

| Tham số (query) | Kiểu | Mặc định | Ghi chú trong Swagger |
|---|---|---|---|
| `Dep_Id` | string | — | — |
| `UserID` | string | (rỗng) | — |

**Response:** **chưa dùng được** khi không có `UserID`.

- Có `Dep_Id`, không có `UserID`: HTTP 200, `{ "code": 403, "message": "msg_no_permission_lock_history", "data": [] }`. Kết quả giống nhau với mã 3 chữ số, 2 chữ số và chuỗi không tồn tại, nên chưa xác định được `Dep_Id` hợp lệ.
- Thiếu `Dep_Id`: HTTP 200, `{ "code": 400, "message": string, "data": { "Dep_Id": [string] } }`.
- Chưa thử với `UserID` (cần mã người dùng thật có quyền). Chưa biết cấu trúc phần tử của `data` khi có dữ liệu.
- `data` rỗng kèm `code` 403 là lỗi quyền, **không** có nghĩa là không có máy hay Lot bị chặn.

## Nhóm Excel

### 21. GET `/api/v1/spc/SPC_Excel`

Dữ liệu xuất Excel theo category và khoảng ngày.

| Tham số (query) | Kiểu | Mặc định | Ghi chú trong Swagger |
|---|---|---|---|
| `CategoryID` | string | — | — |
| `FromDate` | string | — | — |
| `ToDate` | string | — | — |

**Response:** chưa gọi thử.

## Nhóm ExcelError

### 22. GET `/api/v1/spc/SPC_ExcelError`

Dữ liệu xuất Excel về lỗi theo line và ngày.

| Tham số (query) | Kiểu | Mặc định | Ghi chú trong Swagger |
|---|---|---|---|
| `IdLine` | string | — | — |
| `Date` | string | — | — |

**Response:** gọi thử chưa thành công.

HTTP 200, `text/plain`, nội dung `Lỗi kết xuất,null`. Đã thử `IdLine` là mã line hoặc 3 số đầu, `Date` dạng `yyyy-MM`, `yyyy-MM-dd`, `MM/yyyy`. Chưa rõ tham số đúng.

## Nhóm LinkChecksheet

### 23. GET `/api/v1/spc/SPC_LinkChecksheet/GetDetailLinkChecksheet`

Liên kết checksheet của một category.

| Tham số (query) | Kiểu | Mặc định | Ghi chú trong Swagger |
|---|---|---|---|
| `CATEGORY_ID` | string | — | — |

**Response** (`data`):

Mảng object:

| Trường | Kiểu |
|---|---|
| `CATEGORY_ID` | string |
| `CATEGORY_NAME` | string |
| `Check_Sheet_Id` | string |
| `Check_Sheet_Name` | string |
| `List_Option_Checksheet` | string |
| `Machine_Type_Id` | string |
| `ListMachine` | string |
| `Time_Start` | string |
| `Create_Date` | string |
| `Is_Active` | string |
| `Note` | string |
| `Inspection_Item` | string |
| `Machine_Type_Name` | string |
| `Editor_Id` | string |
| `Editor_Name` | string |
| `Action` | string |

### 24. GET `/api/v1/spc/SPC_LinkChecksheet/GetAllLinkChecksheet`

Toàn bộ liên kết checksheet.

Không có tham số.

**Response** (`data`):

Mảng object:

| Trường | Kiểu |
|---|---|
| `CATEGORY_ID` | string |
| `CATEGORY_NAME` | string |
| `Check_Sheet_Id` | string |
| `Check_Sheet_Name` | string |
| `List_Option_Checksheet` | string |
| `Machine_Type_Id` | string |
| `ListMachine` | string |
| `Time_Start` | string |
| `Create_Date` | string |
| `Is_Active` | string |
| `Note` | string |
| `Inspection_Item` | string |
| `Machine_Type_Name` | string |
| `Editor_Id` | string |
| `Editor_Name` | string |
| `Action` | string |

### 25. GET `/api/v1/spc/SPC_LinkChecksheet/GetFormChecksheet`

Form của một checksheet.

| Tham số (query) | Kiểu | Mặc định | Ghi chú trong Swagger |
|---|---|---|---|
| `Check_Sheet_Id` | string | — | — |

**Response** (`data`):

Mảng object:

| Trường | Kiểu |
|---|---|
| `FORM_COMMON_JSON` | string |
| `FORM_JSON` | string |
| `Checksheet_Type` | string |
| `Check_Sheet_Name` | string |
| `Check_Sheet_Id` | string |

## Nhóm Main

### 26. GET `/api/v1/spc/SPC_Main`

Dữ liệu màn hình chính SPC.

| Tham số (query) | Kiểu | Mặc định | Ghi chú trong Swagger |
|---|---|---|---|
| `Category_ID` | string | — | — |
| `FolowType` | string | — | — |
| `Month` | string | — | — |
| `FromDate25` | string | (rỗng) | — |
| `Fdate` | string | (rỗng) | — |
| `Tdate` | string | (rỗng) | — |
| `ProcessId` | string | (rỗng) | — |
| `MachineId` | string | (rỗng) | — |
| `APN` | string | (rỗng) | — |
| `Lot_Id` | string | (rỗng) | — |

**Response:** object, không có `code/message/data`.

Gọi thử với `Category_ID` = mã line, `FolowType` = `Month`, `Month` = `2026-12`.

- `Data_Master` có giới hạn, chỉ số năng lực, hạng mục kiểm tra, loại biểu đồ, quy tắc cảnh báo (`Warning_*`) và danh sách `Error` (rỗng ở line đã thử).
- Các mảng điểm `Xbar`, `R`, `S`, `MR` rỗng ở line đã thử.
- `ListDataDetail.LDataDetail` là mảng lồng mảng, cùng trường với `SPC_Data`. Lần thử trả 31 dòng, trong khi `SPC_Data` trả 52 dòng cho cùng tháng. Chưa rõ lý do.
- **`Month` có vẻ không có tác dụng** (quan sát trên một line MR, 23/12/2026): `Data_Master` và `ListDataDetail` giống hệt nhau với mọi tháng đã gọi, kể cả tháng tương lai. Không được coi giới hạn, chỉ số năng lực hay quy tắc cảnh báo là số liệu của tháng đã yêu cầu.

`Data_Master`:

| Trường | Kiểu |
|---|---|
| `TypeRSMR` | string |
| `Group_Name` | string |
| `Category_Name` | string |
| `Dep_Name` | string |
| `Inspection_Item` | string |
| `CheckList` | string |
| `Control_Chart` | string |
| `Line_Mode` | string |
| `USL` | int |
| `CL` | int |
| `LSL` | int |
| `UCL_Xbar` | int |
| `LCL_Xbar` | number |
| `Cpk` | int |
| `Cp` | int |
| `Cpm` | int |
| `Ppk` | int |
| `Pp` | int |
| `Sigmap` | int |
| `Sigmac` | int |
| `SigmaXbar` | int |
| `Warning_1_1_Xbar` | string |
| `Warning_1_1_XbarType` | chỉ thấy null |
| `Warning_1_1_R` | string |
| `Warning_1_1_S` | string |
| `Warning_1_1_MR` | string |
| `Warning_2_9_Xbar` | string |
| `Warning_2_9_R` | string |
| `Warning_2_9_S` | string |
| `Warning_2_9_MR` | string |
| `Warning_3_6_Xbar` | string |
| `Warning_3_6_R` | string |
| `Warning_3_6_S` | string |
| `Warning_3_6_MR` | string |
| `Warning_4_14_Xbar` | string |
| `Warning_4_14_R` | string |
| `Warning_4_14_S` | string |
| `Warning_4_14_MR` | string |
| `Warning_5_2_3Xbar` | string |
| `Warning_6_4_5_Xbar` | string |
| `Warning_7_15_Point_Xbar` | string |
| `Warning_8_8_Point_Xbar` | string |
| `Warning_Excel_0_PointOver_USL_LSL` | string |
| `NumberError` | int |
| `ChangeUSLLSL` | bool |
| `Error` | mảng |

`Xbar_Chart`:

| Trường | Kiểu |
|---|---|
| `Xbar` | mảng |
| `XbarUCL_S` | int |
| `XbarCL_S` | int |
| `XbarLCL_S` | int |
| `MuPlus1σ` | number |
| `MuMinus1σ` | number |
| `MuPlus2σ` | number |
| `MuMinus2σ` | number |
| `USL` | int |
| `LSL` | int |
| `CL` | int |
| `MinY_SHEWHART` | number |
| `MaxY_SHEWHART` | number |
| `IntervalY_SHEWHART` | number |
| `MinY_STANDARD` | number |
| `MaxY_STANDARD` | number |
| `IntervalY_STANDARD` | number |
| `MaxY3` | int |
| `MinY3` | int |
| `IntervalY3` | int |
| `XbarUCL` | int |
| `XbarLCL` | int |
| `XbarCL` | int |
| `Zoom` | int |

`R_Chart`:

| Trường | Kiểu |
|---|---|
| `R` | mảng |
| `RUCL_S` | int |
| `RLCL_S` | int |
| `RCL_S` | int |
| `AvgR` | int |
| `RUCL` | int |
| `RLCL` | int |
| `RCL` | int |

`S_Chart`:

| Trường | Kiểu |
|---|---|
| `S` | mảng |
| `Error` | mảng |
| `SUCL_S` | int |
| `SLCL_S` | int |
| `SCL_S` | int |
| `AvgS` | int |
| `SUCL` | int |
| `SLCL` | int |
| `SCL` | int |

`MR_Chart`:

| Trường | Kiểu |
|---|---|
| `MR` | mảng |
| `AvgMR` | int |
| `MRCL_S` | number |
| `MRUCL_S` | number |
| `MRLCL_S` | int |

`Histogram_Chart`:

| Trường | Kiểu |
|---|---|
| `Histo` | mảng |

`ListDataDetail`:

| Trường | Kiểu |
|---|---|
| `LDataDetail` | mảng |
| `Max` | mảng |
| `Min` | mảng |
| `n` | int |
| `TMax` | int |
| `TMin` | int |
| `ZoomAF40` | int |
| `FolowType` | string |

## Nhóm Trend chart

### 27. GET `/api/v1/spc/SPC_X_Chart`

Dữ liệu biểu đồ xu hướng (X chart).

| Tham số (query) | Kiểu | Mặc định | Ghi chú trong Swagger |
|---|---|---|---|
| `Category_ID` | string | — | — |
| `Language` | string | `vi` | — |
| `Is_AddData_No_Value` | string | `N` | — |
| `Type` | string | `D31` | — |
| `DateFrom` | string | `N` | — |
| `DateTo` | string | `N` | — |

**Response:** object, không có `code/message/data`.

Gọi thử chỉ với `Category_ID`, các tham số khác để mặc định. Nhận 31 điểm (khớp `Type=D31`), `Date` dạng `yyyy-MM-dd`, có giới hạn `USL`, `LSL`, `CL`.

| Trường | Kiểu |
|---|---|
| `Data` | mảng |
| `ListNote` | mảng |
| `LSL` | int |
| `USL` | int |
| `LWL` | string |
| `UWL` | string |
| `CL` | int |
| `SUBGROUPSIZE` | int |
| `CATEGORY_NAME` | string |
| `Control_Chart` | string |
| `Use_MES` | string |

Mỗi phần tử của `Data`:

| Trường | Kiểu |
|---|---|
| `Date` | string |
| `Values` | number |
| `InOrder` | int |
| `Label` | string |
| `Note` | string |
| `Lot_No` | string |
