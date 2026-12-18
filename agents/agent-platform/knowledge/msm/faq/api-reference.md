# 09. API Reference — MSM_MKHC Views API

> Tài liệu tham chiếu cho 14 endpoint đọc view `MSM_MKHC.V_MSM_*` và 6 endpoint đọc view insight `PCB_5M1E_MKHC.V_5M1E_*`. Cột chi tiết: MSM xem [08_VIEW_DICTIONARY.md](08_VIEW_DICTIONARY.md); 5M1E xem [10_PCB_5M1E_VIEW_DICTIONARY.md](10_PCB_5M1E_VIEW_DICTIONARY.md).
> Tài liệu tham chiếu cho 13 endpoint đọc view `MSM_MKHC.V_MSM_*`, 6 endpoint đọc view insight `PCB_5M1E_MKHC.V_5M1E_*` và 15 endpoint đọc base view `PCB_5M1E_MKHC.V_5M1E_*` (tổng 34 view). Cột chi tiết của view 5M1E xem [10_PCB_5M1E_VIEW_DICTIONARY.md](10_PCB_5M1E_VIEW_DICTIONARY.md).
> 3 base view BI (`history-bi`, `mail-bi`, `people-change-bi`) trả email/PII thô — xem §7.
> MMS (Postgres, app FastAPI riêng `api/mms_api`) có mục riêng ở §8: 17 slug Phase 1, envelope khác MSM (không có `data_status`), `/data-as-of` trả object trần.

## 1. Thông tin chung

- Base URL mặc định: `http://127.0.0.1:8765`
- Production: đặt sau reverse proxy TLS, ví dụ `https://api.example.com`
- API base: `/api/v1`
- Auth: header `X-API-Key: <API_KEY>` cho mọi endpoint `/api/v1/*`
- `/health` không cần auth
- Read-only: không có endpoint ghi/cập nhật/xóa
- OpenAPI: `GET /docs`, `GET /openapi.json` (hiện chưa yêu cầu API key; production nên chặn ở reverse proxy nếu cần)

### 1.1 Chạy nhanh

```bash
cd /home/jkl/Projects/QA-ETL/api
set -a; source .env; set +a
.venv/bin/uvicorn msm_api.main:app --host 127.0.0.1 --port 8765 --no-access-log
```

```bash
curl -s http://127.0.0.1:8765/health
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/instruments?page_size=2"
```

## 2. Hợp đồng chung

### 2.1 Response envelope

Mọi endpoint dữ liệu trả cùng một envelope:

```json
{
  "view": "V_MSM_INSTRUMENT",
  "as_of_date": "2026-11-04",
  "data_status": "LOADED",
  "page": 1,
  "page_size": 2,
  "total": 420,
  "items": [
    {"instrument_id": "MSM-001", "instrument_name": "Cân điện tử"}
  ]
}
```

- `view`: tên view Oracle.
- `as_of_date`: as-of toàn cục của miền dữ liệu, không phải cột `AS_OF_DATE` của từng view. MSM lấy từ `V_MSM_DATA_AS_OF`; 5M1E lấy từ `V_5M1E_DATA_AS_OF`.
- `data_status`: `LOADED`, `OK`, `ASSERT_FAILED` hoặc `null`.
- `items`: mảng object; mặc định gồm tất cả cột của view. Dùng `fields` để giới hạn.
- `total`: tổng số dòng khớp filter (sau khi áp dụng các rule đặc biệt như loại sentinel KPI).

### 2.2 Tham số chung cho endpoint dữ liệu

| Param | Kiểu | Mặc định | Mô tả |
|---|---|---|---|
| `page` | integer | 1 | Trang, bắt đầu từ 1. |
| `page_size` | integer | 100 | Số dòng/trang, 1–500. |
| `order_by` | string | order mặc định của view | Cột sắp xếp; phải nằm trong `orderable`. |
| `order` | string | asc | `asc` hoặc `desc`. |
| `fields` | string | tất cả cột | Danh sách cột comma-separated; giảm token khi agent gọi. |

- `page * page_size <= 1_000_000`; vượt → 400.
- Tie-breaker grain được tự nối vào ORDER BY nếu thiếu, để phân trang ổn định.
- `order_by` ngoài whitelist → 400; `fields` ngoài whitelist → 400.
- Query param không khai báo hoặc lặp lại → 400.
- `size` là alias của `page_size` cho tương thích web; nếu gửi cả hai → 400.

### 2.3 Giá trị filter

- **Cờ Y/N:** nhận `Y`, `N`, `true`, `false`, `NULL`. `NULL` = `IS NULL`, không gộp với `N`.
- **Enum:** không phân biệt hoa thường; nhiều giá trị dùng dấu phẩy, ví dụ `due_bucket=OVERDUE,DUE_7D`. Sai → 400 kèm danh sách hợp lệ.
- **Ngày:** `YYYY-MM-DD`; khoảng `*_from`/`*_to` inclusive; `from > to` → 400.
- **Kỳ:** `YYYY-MM`; `from > to` → 400.
- **`q`:** tìm contains trên các cột text được khai báo, tối đa 100 ký tự.

Từ điển giá trị trạng thái/chuỗi text và mapping với web MSM: [11_MSM_WEB_API_MAPPING.md](11_MSM_WEB_API_MAPPING.md#61-từ-điển-giá-trị-trạng-thái--chuỗi-text).

### 2.4 Ngày giờ và NULL

- Cột `date` trả `YYYY-MM-DD`; cột `datetime` trả ISO 8601 (`YYYY-MM-DDTHH:MM:SS`, TIMESTAMP có microseconds).
- `NULL` trả `null`.
- Định dạng do catalog khai báo theo cột, không suy đoán theo giá trị.

### 2.5 Lỗi

| HTTP | Khi nào | Body |
|---|---|---|
| `400` | Filter/order/page/fields/enum/ngày/param lặp hoặc lạ không hợp lệ | `{"detail":"<chuỗi mô tả>"}` |
| `401` | Thiếu/sai API key | `{"detail":"Invalid or missing API key"}` |
| `500` | Lỗi không lường trước | `{"detail":"Internal server error"}` |
| `503` | Không kết nối được DB, pool timeout, query timeout | `{"detail":"Database unavailable"}` |

### 2.6 Giá trị trạng thái & chuỗi text thường gặp

| Cột / nhóm | Giá trị canonical |
|---|---|
| `V_MSM_INSTRUMENT.status` | `Active`, `Unused`, `Broken`, `Scrap`, `Archived`, `Unknown` |
| `calibration_status` / `calibration_status_calc` | `No need calibration`, `Not due yet`, `Overdue`, `Expiring soon`, `In progress`, `Start calibration`, `Unknown` |
| `record_type` | `CURRENT_PENDING`, `COMPLETED`, `CALIBRATED_NOT_JUDGED`, `HISTORY` |
| `due_bucket` | `OVERDUE`, `PAST_NOT_OVERDUE`, `DUE_7D`, `DUE_30D`, `DUE_60D`, `DUE_90D`, `LATER`, `NO_DUE`, `NO_PENDING_RECORD`, `COMPLETED`, `CALIBRATED_NOT_JUDGED`, `HISTORY`, `NOT_ELIGIBLE` |
| `compliance_status` | `COMPLETED_PASS`, `COMPLETED_FAIL`, `RESULT_NO_JUDGMENT`, `NO_PLAN_DATE`, `PLAN_OVERDUE`, `PENDING_ON_TIME` |
| `msa_status` | như `compliance_status` + `NONE` |
| `risk_level` | `HIGH`, `MEDIUM`, `LOW`, `NONE` |
| `action_code` | `ESCALATE`, `SCHEDULE`, `PREPARE_DOCS`, `MONITOR`, `NO_PENDING_RECORD` |
| `due_source` | `FACT`, `DIM` |
| `V_MSM_DATA_AS_OF.status` | `LOADED`, `OK`, `ASSERT_FAILED` |
| `conclusion` | chuỗi ngắn từ nguồn, thường `OK` / `PASS`; trim + upper, tối đa 20 ký tự |

- `calibration_status` là trạng thái nguồn (khớp web `calibrationStatus`); `calibration_status_calc` là trạng thái tính lại tại as-of.
- Để khớp phạm vi web `MSM_MACHINE`, dùng thêm `has_msm=Y&is_placeholder=N` trên `/instruments`.
- Status dạng title case (`Active`, `Not due yet`) khác casing với enum phân tích (uppercase).
- Filter enum không phân biệt hoa thường; response giữ canonical casing.
- Giá trị thực tế có thể ít hơn danh sách trên; mapping chi tiết web ↔ view và giá trị snapshot xem [11_MSM_WEB_API_MAPPING.md §6.1](11_MSM_WEB_API_MAPPING.md#61-từ-điển-giá-trị-trạng-thái--chuỗi-text).

## 3. Danh mục endpoint

| Endpoint | View | Mô tả |
|---|---|---|
| `/api/v1/instruments` | `V_MSM_INSTRUMENT` | Thiết bị đo và bộ phận chính; department_id chỉ lọc PRIMARY_DEPARTMENT_ID |
| `/api/v1/calibrations` | `V_MSM_CALIBRATION` | Lịch sử hiệu chuẩn và phân loại theo as-of |
| `/api/v1/msa-studies` | `V_MSM_MSA_STUDY` | Study MSA và trạng thái tuân thủ |
| `/api/v1/plan-files` | `V_MSM_PLAN_FILE` | Kế hoạch theo tháng và số tài liệu |
| `/api/v1/documents` | `V_MSM_DOCUMENT` | Metadata tài liệu, không có nội dung file |
| `/api/v1/users` | `V_MSM_USER` | User MSM đã mask email |
| `/api/v1/kpi/calibration` | `V_MSM_KPI_CALIBRATION` | KPI hiệu chuẩn theo năm-tháng-bộ phận; loại sentinel 1900 |
| `/api/v1/kpi/msa` | `V_MSM_KPI_MSA` | KPI MSA theo năm-bộ phận |
| `/api/v1/equipment-status` | `V_MSM_EQUIPMENT_STATUS` | Trạng thái tổng hợp thiết bị; department_name không phân biệt hoa thường |
| `/api/v1/data-as-of` | `V_MSM_DATA_AS_OF` | As-of của lần refresh đã commit; view luôn trả 1 dòng |
| `/api/v1/calibration-actions` | `V_MSM_CALIBRATION_ACTION` | Việc cần làm cho hiệu chuẩn; department_name không phân biệt hoa thường |
| `/api/v1/calibration-monthly` | `V_MSM_CALIBRATION_MONTHLY` | Cohort hiệu chuẩn theo tháng và bộ phận |
| `/api/v1/calibration-forecast` | `V_MSM_CALIBRATION_FORECAST` | Dự báo workload hiệu chuẩn 12 tháng theo bộ phận |
| `/api/v1/msa-profiles` | `V_MSM_MSA_PROFILE` | Cấu hình MSA theo máy/năm từ `DIM_MSA_PROFILE`. |
| `/api/v1/5m1e/report-progress` | `V_5M1E_REPORT_PROGRESS` | Tiến độ báo cáo 5M1E; draft/test bị loại khỏi open/stale. |
| `/api/v1/5m1e/step-progress` | `V_5M1E_STEP_PROGRESS` | Trạng thái và hoạt động từng step của báo cáo 5M1E. |
| `/api/v1/5m1e/step-performance` | `V_5M1E_STEP_PERFORMANCE` | Hiệu suất/điểm nghẽn theo step; ALL cho tỷ lệ, OPEN cho stuck. |
| `/api/v1/5m1e/volume-monthly` | `V_5M1E_VOLUME_MONTHLY` | Số báo cáo theo lưới tháng đầy đủ và loại thay đổi. |
| `/api/v1/5m1e/workload-by-person` | `V_5M1E_WORKLOAD_BY_PERSON` | Tải việc theo người và division; current metrics chỉ tính báo cáo open. |
| `/api/v1/5m1e/data-as-of` | `V_5M1E_DATA_AS_OF` | As-of và độ tươi nguồn history của mart 5M1E; view luôn 1 dòng. |
| `/api/v1/views` | catalog | Metadata 20 view, filter, enum, order, alias, department names, domain/schema. |
| `/api/v1/5m1e/department` | `V_5M1E_DEPARTMENT` | Danh mục bộ phận/công đoạn 5M1E. |
| `/api/v1/5m1e/element` | `V_5M1E_ELEMENT` | Định nghĩa field/element của form 5M1E. |
| `/api/v1/5m1e/form-version` | `V_5M1E_FORM_VERSION` | Phiên bản form JSON 5M1E. |
| `/api/v1/5m1e/select-option` | `V_5M1E_SELECT_OPTION` | Danh mục lựa chọn dropdown 5M1E. |
| `/api/v1/5m1e/step-def` | `V_5M1E_STEP_DEF` | Định nghĩa step 5M1E. |
| `/api/v1/5m1e/step-task` | `V_5M1E_STEP_TASK` | Task/sub-step trong định nghĩa quy trình. |
| `/api/v1/5m1e/report` | `V_5M1E_REPORT` | Header báo cáo 5M1E; email đã mask. |
| `/api/v1/5m1e/input` | `V_5M1E_INPUT` | Giá trị nhập theo element; email đã mask. |
| `/api/v1/5m1e/history` | `V_5M1E_HISTORY` | Lịch sử nhập liệu/phê duyệt; email đã mask. |
| `/api/v1/5m1e/history-bi` | `V_5M1E_HISTORY_BI` | Lịch sử dạng BI raw; **chứa email/PII thô**. |
| `/api/v1/5m1e/file` | `V_5M1E_FILE` | Metadata file đính kèm báo cáo, không có nội dung file. |
| `/api/v1/5m1e/step` | `V_5M1E_STEP` | Tiến độ từng step của báo cáo. |
| `/api/v1/5m1e/kpi` | `V_5M1E_KPI` | KPI báo cáo theo tháng và step hiện tại. |
| `/api/v1/5m1e/mail-bi` | `V_5M1E_MAIL_BI` | Danh sách người nhận mail dạng BI raw; **chứa email/PII thô**. |
| `/api/v1/5m1e/people-change-bi` | `V_5M1E_PEOPLE_CHANGE_BI` | Lịch sử thay đổi nhân sự dạng BI raw; **chứa PII thô**. |
| `/api/v1/views` | catalog | Metadata 34 view, filter, enum, order, department names, domain/schema. |
| `/health` | — | Health check API + `SELECT 1 FROM DUAL`; không cần API key. |

## 4. Chi tiết từng endpoint

### 4.1 `GET /api/v1/instruments`

Thiết bị đo và bộ phận chính; department_id chỉ lọc PRIMARY_DEPARTMENT_ID

- View: `V_MSM_INSTRUMENT`
- Grain: `instrument_id`
- Cột chi tiết: [08_VIEW_DICTIONARY.md](08_VIEW_DICTIONARY.md#31-v_msm_instrument)
- Tham số chung: xem §2.2.

**Tham số riêng**

| Param | Kiểu/Ghi chú | Bắt buộc | Mô tả |
|---|---|---|---|
| `instrument_id` | exact | Không | Filter. |
| `instrument_name` | exact | Không | Tên thiết bị. |
| `model` | exact | Không | Model thiết bị. |
| `serial_number` | exact | Không | Số serial. |
| `department_id` | exact | Không | Filter. |
| `is_active` | flag (Y/N/NULL) | Không | Filter. |
| `is_archive` | flag (Y/N/NULL) | Không | Filter. |
| `is_msa` | flag (Y/N/NULL) | Không | Filter. |
| `has_msm` | flag (Y/N/NULL) | Không | Lọc thiết bị có nguồn MSM; dùng `Y` để khớp phạm vi `MSM_MACHINE`. |
| `is_placeholder` | flag (Y/N/NULL) | Không | Lọc dòng placeholder/orphan; dùng `N` để loại orphan. |
| `is_first_calibrated` | flag (Y/N/NULL) | Không | Bản ghi hiệu chuẩn đầu tiên đã có `CALIBRATION_DATE`. |
| `status` | enum; giá trị: Active, Unused, Broken, Scrap, Archived, Unknown | Không | Trạng thái thiết bị (khớp web `status` + giá trị view-only). |
| `calibration_status` | enum; giá trị: No need calibration, Overdue, Expiring soon, In progress, Start calibration, Not due yet, Unknown | Không | Trạng thái nguồn (khớp web `calibrationStatus`). |
| `calibration_status_calc` | enum; giá trị: No need calibration, Overdue, Expiring soon, In progress, Start calibration, Not due yet, Unknown | Không | Trạng thái tính lại tại as-of (dùng cho phân tích). |
| `q` | string, 1–100 ký tự | Không | Contains trên `instrument_id`, `instrument_name`, `model`, `serial_number`, `maker`, `pic`. |

Alias web: `machineId` → `instrument_id`, `machineName` → `q`, `departmentId` → `department_id`, `calibrationStatus` → `calibration_status`, `isMsa` → `is_msa`, `size` → `page_size`.

**Sắp xếp**

- `order_by` hợp lệ: `instrument_id`, `instrument_name`, `model`, `serial_number`, `department_name`, `primary_department_id`, `is_active`, `is_archive`, `is_msa`, `has_msm`, `is_first_calibrated`, `last_calibration_at`, `next_due_at`, `next_calibration_at`, `calibration_date`, `status`, `calibration_status`, `calibration_status_calc`, `registered_at`, `updated_at`.
- Cột bổ sung: `calibration_date` (ngày hiệu chuẩn thực tế mới nhất), `is_first_calibrated` (Y/N).

- Mặc định: `instrument_id` asc. Grain tie-breaker được tự nối nếu thiếu.

**Ví dụ**

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/instruments?is_active=Y&page_size=5"
```


### 4.2 `GET /api/v1/calibrations`

Lịch sử hiệu chuẩn và phân loại theo as-of

- View: `V_MSM_CALIBRATION`
- Grain: `calib_id`
- Cột chi tiết: [08_VIEW_DICTIONARY.md](08_VIEW_DICTIONARY.md#32-v_msm_calibration)
- Tham số chung: xem §2.2.

**Tham số riêng**

| Param | Kiểu/Ghi chú | Bắt buộc | Mô tả |
|---|---|---|---|
| `instrument_id` | exact | Không | Filter. |
| `instrument_name` | exact | Không | Tên thiết bị. |
| `model` | exact | Không | Model thiết bị. |
| `serial_number` | exact | Không | Số serial. |
| `department_id` | exact | Không | Filter. |
| `record_type` | enum; giá trị: CURRENT_PENDING, COMPLETED, CALIBRATED_NOT_JUDGED, HISTORY | Không | Filter. |
| `due_bucket` | enum; giá trị: COMPLETED, CALIBRATED_NOT_JUDGED, HISTORY, NOT_ELIGIBLE, OVERDUE, PAST_NOT_OVERDUE, NO_DUE, DUE_7D, DUE_30D, DUE_60D, DUE_90D, LATER | Không | Filter. |
| `is_overdue` | flag (Y/N/NULL) | Không | Filter. |
| `is_current_pending` | flag (Y/N/NULL) | Không | Filter. |
| `is_actionable` | flag (Y/N/NULL) | Không | Filter. |
| `calibration_from` | ngày, inclusive | Không | Lọc `CALIBRATION_DATE` từ ngày/kỳ. |
| `calibration_to` | ngày, inclusive | Không | Lọc `CALIBRATION_DATE` đến ngày/kỳ. |
| `due_from` | ngày, inclusive | Không | Lọc `DUE_DATE` từ ngày/kỳ. |
| `due_to` | ngày, inclusive | Không | Lọc `DUE_DATE` đến ngày/kỳ. |

**Sắp xếp**

- `order_by` hợp lệ: `calib_id`, `instrument_id`, `instrument_name`, `department_id`, `department_name`, `calibration_date`, `due_date`, `record_type`, `due_bucket`, `days_to_due`, `is_overdue`, `is_current_pending`, `is_actionable`, `as_of_date`, `manager_id`, `approver_id`.

- Mặc định: `calib_id` desc. Grain tie-breaker được tự nối nếu thiếu.

**Ví dụ**

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/calibrations?due_bucket=OVERDUE,DUE_7D&page_size=5"
```


### 4.3 `GET /api/v1/msa-studies`

Study MSA và trạng thái tuân thủ

- View: `V_MSM_MSA_STUDY`
- Grain: `msa_id`
- Cột chi tiết: [08_VIEW_DICTIONARY.md](08_VIEW_DICTIONARY.md#33-v_msm_msa_study)
- Tham số chung: xem §2.2.

**Tham số riêng**

| Param | Kiểu/Ghi chú | Bắt buộc | Mô tả |
|---|---|---|---|
| `instrument_id` | exact | Không | Filter. |
| `instrument_name` | exact | Không | Tên thiết bị. |
| `model` | exact | Không | Model thiết bị. |
| `serial_number` | exact | Không | Số serial. |
| `department_id` | exact | Không | Filter. |
| `study_year` | year (integer) | Không | Filter. |
| `compliance_status` | enum; giá trị: COMPLETED_PASS, COMPLETED_FAIL, RESULT_NO_JUDGMENT, NO_PLAN_DATE, PLAN_OVERDUE, PENDING_ON_TIME | Không | Filter. |
| `is_plan_overdue` | flag (Y/N/NULL) | Không | Filter. |
| `is_result_missing` | flag (Y/N/NULL) | Không | Filter. |
| `is_pass` | flag (Y/N/NULL) | Không | Filter. |
| `is_fail` | flag (Y/N/NULL) | Không | Filter. |
| `plan_from` | ngày, inclusive | Không | Lọc `PLAN_DATE` từ ngày/kỳ. |
| `plan_to` | ngày, inclusive | Không | Lọc `PLAN_DATE` đến ngày/kỳ. |
| `result_from` | ngày, inclusive | Không | Lọc `RESULT_DATE` từ ngày/kỳ. |
| `result_to` | ngày, inclusive | Không | Lọc `RESULT_DATE` đến ngày/kỳ. |

**Sắp xếp**

- `order_by` hợp lệ: `msa_id`, `instrument_id`, `instrument_name`, `study_year`, `department_id`, `department_name`, `plan_date`, `result_date`, `compliance_status`, `is_plan_overdue`, `days_overdue`, `pending_aging_days`, `result_lag_days`, `as_of_date`.

- Mặc định: `msa_id` desc. Grain tie-breaker được tự nối nếu thiếu.

**Ví dụ**

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/msa-studies?study_year=2026&compliance_status=PLAN_OVERDUE"
```


### 4.4 `GET /api/v1/plan-files`

Kế hoạch theo tháng và số tài liệu

- View: `V_MSM_PLAN_FILE`
- Grain: `plan_file_id`
- Cột chi tiết: [08_VIEW_DICTIONARY.md](08_VIEW_DICTIONARY.md#34-v_msm_plan_file)
- Tham số chung: xem §2.2.

**Tham số riêng**

| Param | Kiểu/Ghi chú | Bắt buộc | Mô tả |
|---|---|---|---|
| `year_num` | year (integer) | Không | Filter. |
| `month_num` | month (1-12) | Không | Filter. |
| `has_attachment` | flag (Y/N/NULL) | Không | Filter. |

**Sắp xếp**

- `order_by` hợp lệ: `plan_file_id`, `year_num`, `month_num`, `period_date`, `has_attachment`, `doc_count`.

- Mặc định: `plan_file_id` desc. Grain tie-breaker được tự nối nếu thiếu.

**Ví dụ**

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/plan-files?year_num=2026&month_num=5"
```


### 4.5 `GET /api/v1/documents`

Metadata tài liệu, không có nội dung file

- View: `V_MSM_DOCUMENT`
- Grain: `doc_key`
- Cột chi tiết: [08_VIEW_DICTIONARY.md](08_VIEW_DICTIONARY.md#35-v_msm_document)
- Tham số chung: xem §2.2.

**Tham số riêng**

| Param | Kiểu/Ghi chú | Bắt buộc | Mô tả |
|---|---|---|---|
| `doc_type` | enum; giá trị: CALIB_RECORD_SHEET, CALIB_JUDGE_ATTACHMENT, MACHINE_IMAGE, MACHINE_ATTACHMENT, MSA_GAGE_RR, TRACE_DIAGRAM, PLAN_FILE, CALIB_CERTIFICATE | Không | Filter. |
| `source_table` | enum; giá trị: MSA_JUDGE, MSM_CALIB_JUDGE, MSM_MACHINE, MSM_PLAN_FILE, MSM_TRACE_DIAGRAM | Không | Filter. |
| `source_id` | exact | Không | Filter. |
| `related_entity_id` | exact | Không | Filter. |
| `file_ext` | exact | Không | Filter. |
| `q` | string, 1–100 ký tự | Không | Contains trên `file_name`, `file_url`, `related_entity_name`, `source_id`. |

**Sắp xếp**

- `order_by` hợp lệ: `doc_key`, `doc_type`, `source_table`, `source_id`, `doc_index`, `file_name`, `file_ext`, `loaded_at`.

- Mặc định: `doc_key` asc. Grain tie-breaker được tự nối nếu thiếu.

**Ví dụ**

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/documents?doc_type=MSA_GAGE_RR&page_size=5"
```


### 4.6 `GET /api/v1/users`

User MSM đã mask email

- View: `V_MSM_USER`
- Grain: `user_domain`, `user_name`
- Cột chi tiết: [08_VIEW_DICTIONARY.md](08_VIEW_DICTIONARY.md#36-v_msm_user)
- Tham số chung: xem §2.2.

**Tham số riêng**

| Param | Kiểu/Ghi chú | Bắt buộc | Mô tả |
|---|---|---|---|
| `user_domain` | enum; giá trị: EMAIL, PERMISSION | Không | Filter. |
| `has_email` | flag (Y/N/NULL) | Không | Filter. |
| `send_email` | flag (Y/N/NULL) | Không | Filter. |
| `has_permission` | flag (Y/N/NULL) | Không | Filter. |
| `is_admin` | flag (Y/N/NULL) | Không | Filter. |
| `q` | string, 1–100 ký tự | Không | Contains trên `user_name`, `display_name`, `email_mask`. |

**Sắp xếp**

- `order_by` hợp lệ: `user_domain`, `user_name`, `display_name`, `has_email`, `has_permission`, `is_admin`.

- Mặc định: `user_domain` asc, `user_name` asc. Grain tie-breaker được tự nối nếu thiếu.

**Ví dụ**

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/users?user_domain=PERMISSION"
```


### 4.7 `GET /api/v1/kpi/calibration`

KPI hiệu chuẩn theo năm-tháng-bộ phận; loại sentinel 1900

- View: `V_MSM_KPI_CALIBRATION`
- Grain: `year_num`, `month_num`, `department_id`
- Cột chi tiết: [08_VIEW_DICTIONARY.md](08_VIEW_DICTIONARY.md#37-v_msm_kpi_calibration)
- Tham số chung: xem §2.2.
- Ghi chú: API excludes YEAR_NUM=1900; rows with DUE_DATE_KEY=0 are not counted here.

**Tham số riêng**

| Param | Kiểu/Ghi chú | Bắt buộc | Mô tả |
|---|---|---|---|
| `year_num` | year (integer) | Không | Filter. |
| `month_num` | month (1-12) | Không | Filter. |
| `department_id` | exact | Không | Filter. |

**Sắp xếp**

- `order_by` hợp lệ: `year_num`, `month_num`, `department_id`, `total_rows`, `completed_rows`, `overdue_rows`, `current_pending_rows`.

- Mặc định: `year_num` desc, `month_num` desc, `department_id` asc. Grain tie-breaker được tự nối nếu thiếu.

**Ví dụ**

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/kpi/calibration?year_num=2026&page_size=5"
```

Endpoint tự loại `YEAR_NUM=1900` (sentinel `DUE_DATE_KEY=0`). Truyền `year_num=1900` trả 400.


### 4.8 `GET /api/v1/kpi/msa`

KPI MSA theo năm-bộ phận

- View: `V_MSM_KPI_MSA`
- Grain: `study_year`, `department_id`
- Cột chi tiết: [08_VIEW_DICTIONARY.md](08_VIEW_DICTIONARY.md#38-v_msm_kpi_msa)
- Tham số chung: xem §2.2.

**Tham số riêng**

| Param | Kiểu/Ghi chú | Bắt buộc | Mô tả |
|---|---|---|---|
| `study_year` | year (integer) | Không | Filter. |
| `department_id` | exact | Không | Filter. |

**Sắp xếp**

- `order_by` hợp lệ: `study_year`, `department_id`, `total_rows`, `pass_rows`, `fail_rows`, `pending_rows`.

- Mặc định: `study_year` desc, `department_id` asc. Grain tie-breaker được tự nối nếu thiếu.

**Ví dụ**

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/kpi/msa?study_year=2026"
```


### 4.9 `GET /api/v1/equipment-status`

Trạng thái tổng hợp thiết bị; department_name không phân biệt hoa thường

- View: `V_MSM_EQUIPMENT_STATUS`
- Grain: `instrument_id`
- Cột chi tiết: [08_VIEW_DICTIONARY.md](08_VIEW_DICTIONARY.md#39-v_msm_equipment_status)
- Tham số chung: xem §2.2.

**Tham số riêng**

| Param | Kiểu/Ghi chú | Bắt buộc | Mô tả |
|---|---|---|---|
| `instrument_id` | exact | Không | Filter. |
| `department_name` | exact (không phân biệt hoa thường) | Không | Filter. |
| `is_active` | flag (Y/N/NULL) | Không | Filter. |
| `is_archive` | flag (Y/N/NULL) | Không | Filter. |
| `is_msa` | flag (Y/N/NULL) | Không | Filter. |
| `due_bucket` | enum; giá trị: NOT_ELIGIBLE, NO_PENDING_RECORD, OVERDUE, PAST_NOT_OVERDUE, NO_DUE, DUE_7D, DUE_30D, DUE_60D, DUE_90D, LATER | Không | Filter. |
| `risk_level` | enum; giá trị: HIGH, MEDIUM, LOW, NONE | Không | Filter. |
| `msa_status` | enum; giá trị: COMPLETED_PASS, COMPLETED_FAIL, RESULT_NO_JUDGMENT, NO_PLAN_DATE, PLAN_OVERDUE, PENDING_ON_TIME, NONE | Không | Filter. |
| `is_overdue` | flag (Y/N/NULL) | Không | Filter. |

**Sắp xếp**

- `order_by` hợp lệ: `instrument_id`, `instrument_name`, `department_name`, `is_active`, `is_archive`, `is_msa`, `due_bucket`, `days_to_due`, `next_due_at`, `risk_level`, `msa_status`, `is_overdue`, `completed_count`.

- Mặc định: `instrument_id` asc. Grain tie-breaker được tự nối nếu thiếu.

**Ví dụ**

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/equipment-status?risk_level=HIGH&page_size=5"
```


### 4.10 `GET /api/v1/data-as-of`

As-of của lần refresh đã commit; view luôn trả 1 dòng

- View: `V_MSM_DATA_AS_OF`
- Grain: —
- Cột chi tiết: [08_VIEW_DICTIONARY.md](08_VIEW_DICTIONARY.md#311-v_msm_data_as_of)
- Endpoint đặc biệt: không phân trang, không nhận `page/page_size/order_by/order/fields`.
- Ghi chú: View always returns 1 row; API maps an all-NULL row to empty items.

**Ví dụ**

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/data-as-of"
```

```json
{
  "view": "V_MSM_DATA_AS_OF",
  "as_of_date": "2026-11-04",
  "data_status": "LOADED",
  "page": 1, "page_size": 1, "total": 1,
  "items": [{"as_of_date":"2026-11-04","run_id":"...","finished_at":"...","status":"LOADED","source_scn":9829527}]
}
```

Nếu chưa có run hợp lệ, view vẫn trả 1 dòng toàn NULL; API trả `items: []`, `total: 0`, `as_of_date: null`.


### 4.11 `GET /api/v1/calibration-actions`

Việc cần làm cho hiệu chuẩn; department_name không phân biệt hoa thường

- View: `V_MSM_CALIBRATION_ACTION`
- Grain: `instrument_id`
- Cột chi tiết: [08_VIEW_DICTIONARY.md](08_VIEW_DICTIONARY.md#312-v_msm_calibration_action)
- Tham số chung: xem §2.2.
- Ghi chú: DUE_DATE = NVL(fact DUE_DATE, DIM NEXT_DUE_AT); JSON format date truncates time.

**Tham số riêng**

| Param | Kiểu/Ghi chú | Bắt buộc | Mô tả |
|---|---|---|---|
| `instrument_id` | exact | Không | Filter. |
| `department_name` | exact (không phân biệt hoa thường) | Không | Filter. |
| `action_code` | enum; giá trị: ESCALATE, SCHEDULE, PREPARE_DOCS, MONITOR, NO_PENDING_RECORD | Không | Filter. |
| `risk_level` | enum; giá trị: HIGH, MEDIUM, LOW, NONE | Không | Filter. |
| `due_bucket` | enum; giá trị: OVERDUE, DUE_7D, DUE_30D, DUE_60D, NO_PENDING_RECORD | Không | Filter. |
| `due_source` | enum; giá trị: FACT, DIM | Không | Filter. |

**Sắp xếp**

- `order_by` hợp lệ: `instrument_id`, `instrument_name`, `department_name`, `days_to_due`, `due_date`, `action_code`, `risk_level`, `due_bucket`, `due_source`.

- Mặc định: `instrument_id` asc. Grain tie-breaker được tự nối nếu thiếu.

**Ví dụ**

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/calibration-actions?action_code=ESCALATE"
```


### 4.12 `GET /api/v1/calibration-monthly`

Cohort hiệu chuẩn theo tháng và bộ phận

- View: `V_MSM_CALIBRATION_MONTHLY`
- Grain: `period`, `department_id`
- Cột chi tiết: [08_VIEW_DICTIONARY.md](08_VIEW_DICTIONARY.md#313-v_msm_calibration_monthly)
- Tham số chung: xem §2.2.

**Tham số riêng**

| Param | Kiểu/Ghi chú | Bắt buộc | Mô tả |
|---|---|---|---|
| `department_id` | exact | Không | Filter. |
| `year_num` | year (integer) | Không | Filter. |
| `month_num` | month (1-12) | Không | Filter. |
| `is_partial_month` | flag (Y/N/NULL) | Không | Filter. |
| `period_from` | kỳ YYYY-MM, inclusive | Không | Lọc `PERIOD` từ ngày/kỳ. |
| `period_to` | kỳ YYYY-MM, inclusive | Không | Lọc `PERIOD` đến ngày/kỳ. |

**Sắp xếp**

- `order_by` hợp lệ: `period`, `year_num`, `month_num`, `department_id`, `department_name`, `due_rows`, `on_time_rate_pct`, `completion_rate_pct`, `mom_change_pp`.

- Mặc định: `period` desc, `department_id` asc. Grain tie-breaker được tự nối nếu thiếu.

**Ví dụ**

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/calibration-monthly?period_from=2026-01&period_to=2026-06"
```


### 4.13 `GET /api/v1/calibration-forecast`

Dự báo workload hiệu chuẩn 12 tháng theo bộ phận

- View: `V_MSM_CALIBRATION_FORECAST`
- Grain: `forecast_month`, `department_id`
- Cột chi tiết: [08_VIEW_DICTIONARY.md](08_VIEW_DICTIONARY.md#314-v_msm_calibration_forecast)
- Tham số chung: xem §2.2.

**Tham số riêng**

| Param | Kiểu/Ghi chú | Bắt buộc | Mô tả |
|---|---|---|---|
| `department_id` | exact | Không | Filter. |
| `peak_flag` | flag (Y/N/NULL) | Không | Filter. |
| `forecast_month_from` | kỳ YYYY-MM, inclusive | Không | Lọc `FORECAST_MONTH` từ ngày/kỳ. |
| `forecast_month_to` | kỳ YYYY-MM, inclusive | Không | Lọc `FORECAST_MONTH` đến ngày/kỳ. |

**Sắp xếp**

- `order_by` hợp lệ: `forecast_month`, `month_start`, `department_id`, `department_name`, `expected_workload`, `overdue_carryover`, `peak_flag`.

- Mặc định: `forecast_month` asc, `department_id` asc. Grain tie-breaker được tự nối nếu thiếu.

**Ví dụ**

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/calibration-forecast?forecast_month_from=2026-11&forecast_month_to=2027-10"
```


### 4.14 `GET /api/v1/msa-profiles`

Cấu hình MSA theo máy/năm từ `DIM_MSA_PROFILE`.

- View: `V_MSM_MSA_PROFILE`
- Grain: `msa_machine_id`
- Cột chi tiết: [08_VIEW_DICTIONARY.md](08_VIEW_DICTIONARY.md#310-v_msm_msa_profile)
- Tham số chung: xem §2.2.

**Tham số riêng**

| Param | Kiểu/Ghi chú | Bắt buộc | Mô tả |
|---|---|---|---|
| `msa_machine_id` | exact | Không | ID dòng `MSA_MACHINE`. |
| `instrument_id` | exact | Không | Mã thiết bị (`machineId`). |
| `department_id` | exact | Không | Mã bộ phận. |
| `study_year` | year (integer) | Không | Năm đánh giá (`year`). |
| `is_archive` | flag (Y/N/NULL) | Không | Đã lưu trữ. |
| `is_periodic` | flag (Y/N/NULL) | Không | Đánh giá định kỳ. |
| `link_msm` | flag (Y/N/NULL) | Không | Liên kết MSM. |
| `q` | string, 1–100 ký tự | Không | Contains trên `instrument_id`, `instrument_name`, `characteristics`, `prd_sample`, `other`. |

**Sắp xếp**

- `order_by` hợp lệ: `msa_machine_id`, `instrument_id`, `instrument_name`, `department_id`, `study_year`, `is_archive`, `periodic`, `created_at`, `created_at_unix`.
- Mặc định: `study_year` desc, `instrument_id` asc, `msa_machine_id` asc.

**Ví dụ**

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/msa-profiles?study_year=2026&is_archive=N&page_size=5"
```

> View này thay thế phần cấu hình `MSA_MACHINE` còn thiếu. Mô hình 4 kỳ `_1.._4` vẫn chưa có vì nguồn `MSA_JUDGE` hiện một kỳ/năm. `AGENT_RO` đã được grant `SELECT` trên `V_MSM_MSA_PROFILE`.

### 4.15 Web-compatible endpoints (`/api/v1/web/*`)

Mỗi endpoint dữ liệu **MSM** có thêm bản tương thích web cùng đường dẫn dưới `/api/v1/web` (ví dụ `/api/v1/web/instruments`).

- Cùng auth `X-API-Key`, cùng filter/alias/pagination.
- Response dạng web:
```json
{
  "code": 200,
  "success": true,
  "message": "Success",
  "data": [{"instrument_id": "MSM-001"}],
  "pagination": {
    "currentPage": 1,
    "pageSize": 100,
    "totalItems": 420,
    "totalPages": 5
  }
}
```
- Không có bản web cho `/data-as-of`, `/views` và các endpoint `/5m1e/*`.
- Ví dụ:
```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/web/instruments?machineId=MSM-001&calibrationStatus=Overdue&size=5"
```

### 4.16 `GET /api/v1/5m1e/report-progress`

Tiến độ báo cáo 5M1E; draft/test bị loại khỏi open/stale

- View: `V_5M1E_REPORT_PROGRESS` (schema `PCB_5M1E_SCHEMA`, mặc định `PCB_5M1E_MKHC`)
- Grain: `report_id`
- Cột chi tiết: [10_PCB_5M1E_VIEW_DICTIONARY.md §4.1](10_PCB_5M1E_VIEW_DICTIONARY.md#41-v_5m1e_report_progress)
- Tham số chung: xem §2.2.
- Ghi chú: release = đóng báo cáo; `IS_OPEN='Y'` khi chưa xóa, chưa release và không nháp. `IS_DRAFT='Y'` khi `STEP_COUNT=0` và chưa release. `IS_STALE='Y'` chỉ khi `IS_OPEN='Y'` và `DAYS_SINCE_LAST_INPUT >= 30`; `SOURCE_LAG_DAYS >= 23` là cảnh báo độ tươi pipeline riêng.

**Tham số riêng**

| Param | Kiểu/Ghi chú | Bắt buộc | Mô tả |
|---|---|---|---|
| `report_id` | exact | Không | Filter. |
| `current_step_id` | exact | Không | Step hiện tại. |
| `change_type_code` | enum; giá trị: `NEW_EQUIPMENT`, `EQUIPMENT_TOOLING`, `METHOD_CONDITION`, `OTHER`, `UNKNOWN` | Không | Mã loại thay đổi; nhận comma-separated. |
| `is_open` | flag (Y/N/NULL) | Không | Báo cáo đang mở. |
| `is_draft` | flag (Y/N/NULL) | Không | Báo cáo nháp/test. |
| `is_stale` | flag (Y/N/NULL) | Không | Báo cáo mở và lâu không có hoạt động. |
| `is_completed_report` | flag (Y/N/NULL) | Không | Cờ hoàn thành gốc. |
| `is_deleted` | flag (Y/N/NULL) | Không | Worklist nên dùng `N`. |
| `is_released` | flag (Y/N/NULL) | Không | Báo cáo đã release. |
| `report_date_from` / `report_date_to` | ngày, inclusive | Không | Lọc `REPORT_DATE`. |
| `release_date_from` / `release_date_to` | ngày, inclusive | Không | Lọc `RELEASE_DATE`. |
| `q` | string, 1–100 ký tự | Không | Contains trên `report_id`, `creator`, `change_type`, `change_type_source`, `current_step_name`. |

**Sắp xếp**

- `order_by` hợp lệ: `report_id`, `report_date`, `release_date`, `change_type_code`, `current_step_id`, `report_age_days`, `lead_time_days`, `completion_pct`, `closure_pct`, `last_input_at`, `days_since_last_input`, `is_open`, `is_stale`, `is_draft`.
- Mặc định: `report_date` desc, `report_id` asc.

**Ví dụ**

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/5m1e/report-progress?is_open=Y&page_size=10"
```

### 4.17 `GET /api/v1/5m1e/step-progress`

Trạng thái và hoạt động từng step của báo cáo 5M1E

- View: `V_5M1E_STEP_PROGRESS`
- Grain: `report_id`, `step_id`
- Cột chi tiết: [10_PCB_5M1E_VIEW_DICTIONARY.md §4.2](10_PCB_5M1E_VIEW_DICTIONARY.md#42-v_5m1e_step_progress)
- Tham số chung: xem §2.2.
- Ghi chú: `DAYS_TO_NEXT_STEP_START` là khoảng cách theo thời gian thực, không phải cycle time; luôn đọc kèm `HAS_TIMESTAMP`/`HAS_NEXT_STEP_START`.

**Tham số riêng**

| Param | Kiểu/Ghi chú | Bắt buộc | Mô tả |
|---|---|---|---|
| `report_id` | exact | Không | Filter. |
| `step_id` | exact | Không | Mã step cha (không dùng `STEP_CODE` sub-step). |
| `step_order` | int | Không | Sai định dạng trả `400`. |
| `progress_status` | enum; giá trị: `0`, `1`, `2`, `3` | Không | Mã trạng thái. |
| `is_current` | flag (Y/N/NULL) | Không | Step hiện tại. |
| `is_completed` | flag (Y/N/NULL) | Không | Step hoàn thành. |
| `is_skipped` | flag (Y/N/NULL) | Không | Step bỏ qua. |
| `is_not_started` | flag (Y/N/NULL) | Không | Step chưa làm. |
| `has_timestamp` | flag (Y/N/NULL) | Không | Có mốc thời gian. |
| `has_next_step_start` | flag (Y/N/NULL) | Không | Có mốc step kế tiếp. |
| `is_open` | flag (Y/N/NULL) | Không | Báo cáo đang mở. |
| `is_released` | flag (Y/N/NULL) | Không | Báo cáo đã release. |
| `first_input_at_from` / `first_input_at_to` | ngày, inclusive | Không | Lọc `FIRST_INPUT_AT`. |
| `last_input_at_from` / `last_input_at_to` | ngày, inclusive | Không | Lọc `LAST_INPUT_AT`. |
| `q` | string, 1–100 ký tự | Không | Contains trên `report_id`, `step_id`, `group_step_name`, `executors`. |

**Sắp xếp**

- `order_by` hợp lệ: `report_id`, `step_id`, `step_order`, `progress_status`, `is_open`, `is_released`, `first_input_at`, `last_input_at`, `days_to_next_step_start`, `input_event_count`.
- Mặc định: `report_id` asc, `step_order` asc.

**Ví dụ**

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/5m1e/step-progress?report_id=REPORT-001&page_size=10"
```

### 4.18 `GET /api/v1/5m1e/step-performance`

Hiệu suất và điểm nghẽn theo step; ALL cho tỷ lệ, OPEN cho stuck

- View: `V_5M1E_STEP_PERFORMANCE`
- Grain: `step_id`
- Cột chi tiết: [10_PCB_5M1E_VIEW_DICTIONARY.md §4.3](10_PCB_5M1E_VIEW_DICTIONARY.md#43-v_5m1e_step_performance)
- Tham số chung: xem §2.2.
- Ghi chú: cột không tiền tố là phạm vi ALL (mọi báo cáo chưa xóa); cột `OPEN_*`, `STUCK_*`, `AVG_STUCK_AGE_DAYS`, `MAX_STUCK_AGE_DAYS`, `BOTTLENECK_RANK` chỉ tính báo cáo `IS_OPEN='Y'`.

**Tham số riêng**

| Param | Kiểu/Ghi chú | Bắt buộc | Mô tả |
|---|---|---|---|
| `step_id` | exact | Không | Mã step. |
| `step_order` | int | Không | Sai định dạng trả `400`. |
| `bottleneck_rank` | int | Không | Chỉ đọc khi khác `NULL`. |

**Sắp xếp**

- `order_by` hợp lệ: `step_id`, `step_order`, `reports_in_scope`, `reports_reached`, `current_count`, `stuck_count`, `not_started_count`, `other_count`, `completion_rate_pct`, `skip_rate_pct`, `open_completion_rate_pct`, `avg_stuck_age_days`, `avg_days_to_next_step_start`, `bottleneck_rank`.
- Mặc định: `bottleneck_rank` asc, `step_order` asc.

**Ví dụ**

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/5m1e/step-performance?bottleneck_rank=1"
```

### 4.19 `GET /api/v1/5m1e/volume-monthly`

Số báo cáo theo lưới tháng đầy đủ và loại thay đổi

- View: `V_5M1E_VOLUME_MONTHLY`
- Grain: `year_num`, `month_num`, `change_type_code`
- Cột chi tiết: [10_PCB_5M1E_VIEW_DICTIONARY.md §4.4](10_PCB_5M1E_VIEW_DICTIONARY.md#44-v_5m1e_volume_monthly)
- Tham số chung: xem §2.2.
- Ghi chú: lưới đầy đủ tháng × 5 loại; tháng trống có `REPORT_COUNT=0`. Không có dòng tổng “all change types”.

**Tham số riêng**

| Param | Kiểu/Ghi chú | Bắt buộc | Mô tả |
|---|---|---|---|
| `year_num` | year (integer) | Không | Filter. |
| `month_num` | month (1-12) | Không | Filter. |
| `change_type_code` | enum; giá trị: `NEW_EQUIPMENT`, `EQUIPMENT_TOOLING`, `METHOD_CONDITION`, `OTHER`, `UNKNOWN` | Không | Mã loại thay đổi. |
| `period_from` / `period_to` | kỳ YYYY-MM, inclusive | Không | Lọc `PERIOD`. |

**Sắp xếp**

- `order_by` hợp lệ: `year_num`, `month_num`, `period`, `change_type_code`, `change_type_order`, `report_count`, `released_count`, `avg_lead_time_days`, `avg_age_days`, `mom_change`.
- Mặc định: `year_num` desc, `month_num` desc, `change_type_order` asc.

**Ví dụ**

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/5m1e/volume-monthly?period_from=2026-01&period_to=2026-11"
```

### 4.20 `GET /api/v1/5m1e/workload-by-person`

Tải việc theo người và division; current metrics chỉ tính báo cáo open

- View: `V_5M1E_WORKLOAD_BY_PERSON`
- Grain: `executor`, `division_name`
- Cột chi tiết: [10_PCB_5M1E_VIEW_DICTIONARY.md §4.5](10_PCB_5M1E_VIEW_DICTIONARY.md#45-v_5m1e_workload_by_person)
- Tham số chung: xem §2.2.
- Ghi chú: một người có thể có nhiều dòng nếu thuộc nhiều division; `REPORTS_TOUCHED` có thể đếm trùng giữa các dòng. Không có email.

**Tham số riêng**

| Param | Kiểu/Ghi chú | Bắt buộc | Mô tả |
|---|---|---|---|
| `executor` | exact, không phân biệt hoa thường | Không | Tên người sau chuẩn hóa. |
| `division_name` | exact, không phân biệt hoa thường | Không | Division; `NULL` là nhóm `N/A`/rỗng. |

**Sắp xếp**

- `order_by` hợp lệ: `executor`, `division_name`, `reports_touched`, `steps_completed`, `steps_current`, `current_step_reports`, `last_activity_at`.
- Mặc định: `current_step_reports` desc, `steps_current` desc, `executor` asc.

**Ví dụ**

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/5m1e/workload-by-person?division_name=QA&page_size=10"
```

### 4.21 `GET /api/v1/5m1e/data-as-of`

As-of và độ tươi nguồn history của mart 5M1E

- View: `V_5M1E_DATA_AS_OF` (schema `PCB_5M1E_SCHEMA`)
- Grain: — (single row)
- Cột chi tiết: [10_PCB_5M1E_VIEW_DICTIONARY.md §4.6](10_PCB_5M1E_VIEW_DICTIONARY.md#46-v_5m1e_data_as_of)
- Endpoint đặc biệt: không phân trang, không nhận `page/page_size/order_by/order/fields`.
- Ghi chú: view luôn trả 1 dòng; dòng toàn `NULL` được API chuẩn hóa thành `items: []`, `total: 0`. `SOURCE_LAG_DAYS` là tín hiệu độ tươi nguồn history; cảnh báo khi `>= 23`.

**Ví dụ**

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/5m1e/data-as-of"
```

```json
{
  "view": "V_5M1E_DATA_AS_OF",
  "as_of_date": "2026-11-10",
  "data_status": "OK",
  "page": 1, "page_size": 1, "total": 1,
  "items": [{"as_of_date":"2026-11-10","run_id":"...","finished_at":"...","status":"OK","source_scn":9829527,"source_last_input_at":"2026-10-12T00:00:00","source_lag_days":29}]
}
```

### 4.20 Base view endpoints (15)

Cùng envelope, auth và tham số chung (§2). Cột chi tiết xem [10_PCB_5M1E_VIEW_DICTIONARY.md §1.1](10_PCB_5M1E_VIEW_DICTIONARY.md#11-danh-mục-endpoint-và-grain). Mỗi endpoint dưới đây có một ví dụ gọi; thay `$MSM_API_KEY` bằng khóa hợp lệ. Không log query string/`q`, nhất là với 3 endpoint BI.

**`GET /api/v1/5m1e/department`** — danh mục bộ phận/công đoạn.

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/5m1e/department?is_default=Y&page_size=10"
```

**`GET /api/v1/5m1e/element`** — định nghĩa field/element của form.

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/5m1e/element?step_id=01&page_size=10"
```

**`GET /api/v1/5m1e/form-version`** — phiên bản form JSON.

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/5m1e/form-version?is_latest=Y&page_size=10"
```

**`GET /api/v1/5m1e/select-option`** — danh mục lựa chọn dropdown.

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/5m1e/select-option?deleted=N&page_size=10"
```

**`GET /api/v1/5m1e/step-def`** — định nghĩa step.

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/5m1e/step-def?is_defined=Y&page_size=10"
```

**`GET /api/v1/5m1e/step-task`** — task/sub-step trong quy trình.

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/5m1e/step-task?parent_step_id=01&page_size=10"
```

**`GET /api/v1/5m1e/report`** — header báo cáo (email đã mask).

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/5m1e/report?is_deleted=N&page_size=10"
```

**`GET /api/v1/5m1e/input`** — giá trị nhập theo element (email đã mask).

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/5m1e/input?report_id=REPORT-001&page_size=10"
```

**`GET /api/v1/5m1e/history`** — lịch sử nhập liệu/phê duyệt (email đã mask).

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/5m1e/history?report_id=REPORT-001&page_size=10"
```

**`GET /api/v1/5m1e/history-bi`** — lịch sử dạng BI raw; **email/comment thô, chỉ cho BI được ủy quyền**.

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/5m1e/history-bi?report_id=REPORT-001&page_size=10"
```

**`GET /api/v1/5m1e/file`** — metadata file đính kèm.

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/5m1e/file?report_id=REPORT-001&page_size=10"
```

**`GET /api/v1/5m1e/step`** — tiến độ từng step của báo cáo.

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/5m1e/step?report_id=REPORT-001&page_size=10"
```

**`GET /api/v1/5m1e/kpi`** — KPI báo cáo theo tháng/step hiện tại.

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/5m1e/kpi?report_year=2026&page_size=10"
```

**`GET /api/v1/5m1e/mail-bi`** — danh sách người nhận mail dạng BI raw; **email/PII thô, chỉ cho BI được ủy quyền**.

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/5m1e/mail-bi?source_table=MAIL_MANAGE&page_size=10"
```

**`GET /api/v1/5m1e/people-change-bi`** — lịch sử thay đổi nhân sự dạng BI raw; **PII thô, chỉ cho BI được ủy quyền**.

```bash
curl -s -H "X-API-Key: $MSM_API_KEY" \
  "http://127.0.0.1:8765/api/v1/5m1e/people-change-bi?report_id=REPORT-001&page_size=10"
```

## 5. `GET /api/v1/views`

Trả catalog cho agent, không phân trang, không nhận query param.

```json
{
  "views": [
    {
      "name": "V_MSM_INSTRUMENT",
      "path": "/api/v1/instruments",
      "description": "Thiết bị đo và bộ phận chính; department_id chỉ lọc PRIMARY_DEPARTMENT_ID",
      "grain": ["instrument_id"],
      "notes": [],
      "columns": [{"name": "instrument_id", "type": "VARCHAR2", "nullable": false}],
      "filters": [{"name": "calibration_status_calc", "column": "CALIBRATION_STATUS_CALC", "kind": "enum", "allowed_values": ["No need calibration", "Overdue", "Expiring soon", "In progress", "Start calibration", "Not due yet", "Unknown"]}],
      "ranges": [],
      "q_columns": ["instrument_id", "instrument_name"],
      "orderable": ["instrument_id", "instrument_name"],
      "default_order": [{"column": "instrument_id", "direction": "asc"}],
      "has_as_of_column": false,
      "aliases": {"machineId": "instrument_id", "machineName": "q", "size": "page_size"},
      "domain": "msm",
      "schema": "MSM_MKHC"
    },
    ...
  ],
  "filter_values": {"department_name": ["Khuôn", "QA"]}
}
```

- `allowed_values` giúp agent không đoán sai enum.
- `domain` là `msm` hoặc `5m1e`; `schema` được resolve từ `ORACLE_SCHEMA`/`PCB_5M1E_SCHEMA`.
- `filter_values.department_name` lấy DISTINCT từ `V_MSM_INSTRUMENT`, dùng cho các endpoint MSM có filter `department_name`; không áp dụng cho 5M1E.
- `aliases` ánh xạ tên tham số kiểu web sang tên canonical (Phase 3a).
- Endpoint yêu cầu `X-API-Key`.

## 6. `GET /health`

Không cần API key. Kiểm tra API và DB bằng `SELECT 1 FROM DUAL`.

```json
{"status":"ok","db":"ok"}
```

Nếu DB không sẵn sàng: `503` với `{"detail":"Database unavailable"}`.

## 7. Ghi chú vận hành

- API chỉ đọc; user Oracle phải là principal read-only.
- `as_of_date`/`data_status` phản ánh lần refresh đã commit; agent nên nêu rõ khi `data_status != OK`.
- `V_MSM_KPI_CALIBRATION` loại sentinel 1900; không cộng `total_rows` của endpoint này để so với `/calibrations`.
- `department_name` ở `/equipment-status` và `/calibration-actions` không phân biệt hoa thường; view không có `department_id`.
- `/instruments?department_id=` chỉ lọc bộ phận chính (`PRIMARY_DEPARTMENT_ID`).
- Với 5M1E: release = đóng báo cáo; `IS_OPEN='Y'` khi chưa xóa, chưa release, không nháp. Báo cáo nháp/test có `STEP_COUNT=0` và `IS_DRAFT='Y'`; lọc `is_draft=N` cho worklist.
- Với 5M1E: kiểm tra `is_stale`/`SOURCE_LAG_DAYS` trước khi kết luận báo cáo bị bỏ quên; cảnh báo độ tươi khi `SOURCE_LAG_DAYS >= 23`.
- Cột không tiền tố ở `/5m1e/step-performance` là phạm vi ALL; cột `OPEN_*`/`STUCK_*` chỉ tính báo cáo open.
- Không log query string/`q`; chạy uvicorn với `--no-access-log`.
- `/api/v1/5m1e/history-bi`, `/api/v1/5m1e/mail-bi`, `/api/v1/5m1e/people-change-bi` trả **email/PII thô** (`EMAIL_ADDRESS`, `MODIFIED_PERSON`, `PERSON_INPUTTED`, `APPROVER`, comment/lý do). Chỉ dùng cho BI được ủy quyền; agent Q&A nên dùng các base view đã mask hoặc 6 view insight. Không log query của 3 endpoint này.
- Principal đọc (`VTEADZ`, truyền qua `ORACLE_USER`) hiện có **đặc quyền rộng** trên schema; các `GRANT SELECT` chỉ là khai báo hợp đồng, không phải ranh giới bảo mật. Rủi ro này được chấp nhận và ghi nhận tại [10_PCB_5M1E_VIEW_DICTIONARY.md §1.2](10_PCB_5M1E_VIEW_DICTIONARY.md#12-dữ-liệu-nhạy-cảm-và-quyền-principal).
- Nên đặt sau reverse proxy TLS trước khi cho máy khác truy cập.

## 8. MMS Views API — Postgres (`api/mms_api`, 17 slug Phase 1)

MMS là **app FastAPI riêng** (`mms_api.main:app`, cùng repo `api/`, thường chạy cổng khác MSM — ví dụ 8766 trên harness), đọc schema Postgres `mms_mkhc` bằng role `api_ro` qua pgmart failover (mặc định node `db1`; Plan 3 chưa bootstrap db2). Cột chi tiết từng view: [16_MMS_VIEW_DICTIONARY.md](16_MMS_VIEW_DICTIONARY.md). Mô hình/ETL: [15_MMS_MART_DIM_FACT.md](15_MMS_MART_DIM_FACT.md).

> [!IMPORTANT]
> **Quyết định prefix cho đội agent:** server tự dựng prefix `/api/v1`. Client đặt `MMS_VIEW_API_URL` là base **không chứa** `/api/v1` (ví dụ `http://host:8766`), rồi gọi `/api/v1/<slug>` như bảng dưới. Tài liệu hợp đồng gốc của đội agent cần sửa theo quyết định này khi bàn giao.

### 8.1 Hợp đồng chung MMS

- Auth: header `X-API-Key` **chỉ bắt buộc khi `MMS_API_KEY` được cấu hình** (đặt thì phải ≥ 16 ký tự). Chưa cấu hình (trống) = không xác thực — chỉ dành cho dev/test. `/health` không cần key.
- List endpoint trả envelope đúng 6 khóa (khác MSM: **không có `data_status`**):
  ```json
  {"view":"v_mms_machine","as_of_date":"2026-12-08","page":1,"page_size":2,"total":418,"items":[{"machine_id":"…"}]}
  ```
  `as_of_date` lấy từ `v_mms_data_as_of.as_of_date` (mốc `data_max_at::date`), không phải cột của từng view.
- `GET /api/v1/data-as-of` trả **object trần** (không envelope), ví dụ harness sau full (`c3db0376-…`): `{"extracted_at":"2026-12-11T01:39:23","data_max_at":"2026-12-08T14:40:13","as_of_date":"2026-12-08","source_scn":16881195,"run_id":"c3db0376-8360-45f4-ae47-1377b9ec46d1","mode":"full","row_counts":"…"}`. Chưa có run `OK` → object toàn `null`.
- `GET /api/v1/views` trả `{"views":[…]}` metadata catalog (gồm `required_all`/`required_any`, type/nullable, grain, orderable) — không có `filter_values`/`data_status` như MSM.
- Tham số chung list endpoint: `page` (mặc định 1), `page_size` (mặc định 100, 1–500; alias `size`), `order_by` (whitelist theo view), `order` (`asc`/`desc`), `fields` (whitelist, comma-separated). `page * page_size <= 1_000_000`; param lạ/lặp hoặc `fields`/`order_by` ngoài whitelist → 400. Alias `query` → `q` (chỉ `machines` khai báo `q`).
- Kiểu filter MMS: `exact`, `contains` (ILIKE không phân biệt hoa thường, dùng cho `label`), `period` (`YYYY-MM` hợp lệ, sai → 400), `switch` (`true`/`Y`/`1` bật lọc `= 'Y'`, `false`/`N`/`0` không lọc). Range ngày dùng chung tên `from_date`/`to_date` (inclusive).
- Lỗi: `400` tham số/ràng buộc bắt buộc/enum-ngày-period sai; `401` thiếu/sai key (chỉ khi đã cấu hình `MMS_API_KEY`); `503 {"detail":"Database unavailable"}` khi DB không kết nối được hoặc query vượt `statement_timeout` (mặc định 15 s — xem giới hạn `monitor-points` ở §8.3); `500` lỗi không lường trước.

### 8.2 Bảng 17 slug Phase 1

| # | Endpoint | View | Tham số riêng | Ràng buộc |
|---|---|---|---|---|
| 1 | `GET /api/v1/data-as-of` | `v_mms_data_as_of` | — (object trần, không tham số) | 1 dòng; toàn NULL khi chưa có run OK |
| 2 | `GET /api/v1/machines` | `v_mms_machine` | `machine_type_id` exact; `active_only` switch→`is_active`; `q`/`query` trên `machine_id`, `machine_type_name` | mặc định `machine_id` asc |
| 3 | `GET /api/v1/machine-current-state` | `v_mms_machine_current_state` | `machine_id` exact | — |
| 4 | `GET /api/v1/downtime` | `v_mms_downtime` | `machine_id` exact; `from_date`/`to_date` trên `start_at::date` | **bắt buộc cả ba** `machine_id`, `from_date`, `to_date` |
| 5 | `GET /api/v1/downtime-reason-daily` | `v_mms_downtime_reason_daily` | `machine_id`; range `data_date` | — |
| 6 | `GET /api/v1/output-shift` | `v_mms_output_shift` | `machine_id`; range `day_date` | — |
| 7 | `GET /api/v1/oee-daily` | `v_mms_oee_daily` | `machine_id`; range `data_date` | `performance_pct` luôn NULL |
| 8 | `GET /api/v1/availability-daily` | `v_mms_availability_daily` | `machine_id`; range `data_date` | — |
| 9 | `GET /api/v1/monitor-points` | `v_mms_monitor_point` | `label` contains→`label_vi`; `command_code` exact | xem giới hạn timeout §8.3 |
| 10 | `GET /api/v1/monitor-latest` | `v_mms_monitor_latest` | `machine_id`, `command_code` exact | **bắt buộc ít nhất một** trong hai; không lọc → xem doc 15 §8 |
| 11 | `GET /api/v1/monitor-out-of-spec` | `v_mms_monitor_out_of_spec` | `machine_id`, `command_code`, `label` contains; range `data_date` | — |
| 12 | `GET /api/v1/pm-tasks` | `v_mms_pm_task` | `machine_id`, `status_code` exact; `overdue_only` switch→`is_overdue`; range `plan_date` | **bắt buộc ít nhất một:** `machine_id`/`status_code`/`from_date`/`to_date`/`overdue_only=true` (switch chỉ tính khi bật) |
| 13 | `GET /api/v1/pm-overdue` | `v_mms_pm_overdue` | `machine_id`; range `week_start_date` | — |
| 14 | `GET /api/v1/pm-completion-monthly` | `v_mms_pm_completion_monthly` | `month` period; `machine_id` | `basis` luôn `STATUS` |
| 15 | `GET /api/v1/work-orders` | `v_mms_work_order` | `machine_id`, `status_code`, `wo_code` exact; `overdue_only` switch | — |
| 16 | `GET /api/v1/wo-daily-reports` | `v_mms_wo_daily_report` | `wo_code`, `machine_id` exact | `confirm_*`/`cancel_*` luôn NULL (placeholder, doc 15 §8) |
| 17 | `GET /api/v1/material-usage` | `v_mms_material_usage` | `month` period, `machine_id`, `material_id` | — |

Ví dụ:

```bash
curl -s -H "X-API-Key: $MMS_API_KEY" "http://127.0.0.1:8766/api/v1/machines?page_size=2"
curl -s -H "X-API-Key: $MMS_API_KEY" "http://127.0.0.1:8766/api/v1/downtime?machine_id=E201-01&from_date=2026-12-01&to_date=2026-12-31"
curl -s "http://127.0.0.1:8766/api/v1/data-as-of"
```

Chưa expose API (Phase 2, đọc SQL trực tiếp): `v_mms_machine_state`, `v_mms_pm_check_result`, `v_mms_issue`, `v_mms_pr`, `v_mms_error_config`, `v_mms_team_member`, `v_mms_label_gap`.

### 8.3 Giới hạn hiệu năng đã đo (harness, Task 9)

- Smoke trên dữ liệu harness thật: **16/17 slug HTTP 200** ở timeout mặc định; `data-as-of`/`machines` ~0,1 s, các slug có lọc theo khoảng ngày/máy đa số < 1 s (riêng `oee-daily` 2,43 s, `machine-current-state` 3,30 s ở lần gọi đầu).
- `monitor-points` không lọc: **503 ở timeout mặc định 15 s, 200 ở 60 s** (~21 s). Vận hành nâng bằng env `MMS_QUERY_TIMEOUT_MS` (ms) trong cấu hình `mms_api`; quyết định chính thức (nâng timeout / vật chất hóa / index) chưa chốt — xem doc 15 §8.
- `monitor-latest` bắt buộc lọc nên đường API đo 0,21 s với một máy; truy vấn SQL không lọc cùng view mất 5,77 s (phải tránh ngoài API).

## 9. Liên kết

- Từ điển cột MSM: [08_VIEW_DICTIONARY.md](08_VIEW_DICTIONARY.md)
- Từ điển cột 5M1E: [10_PCB_5M1E_VIEW_DICTIONARY.md](10_PCB_5M1E_VIEW_DICTIONARY.md)
- Mapping với API web MSM: [11_MSM_WEB_API_MAPPING.md](11_MSM_WEB_API_MAPPING.md)
- So sánh web API hiện hành: [12_WEB_API_VS_MSM_MKHC.md](12_WEB_API_VS_MSM_MKHC.md)
- Từ điển cột MMS: [16_MMS_VIEW_DICTIONARY.md](16_MMS_VIEW_DICTIONARY.md)
- Mô hình/ETL MMS: [15_MMS_MART_DIM_FACT.md](15_MMS_MART_DIM_FACT.md)
- Mô hình DIM/FACT: [07_MSM_MART_DIM_FACT.md](07_MSM_MART_DIM_FACT.md)
- Thiết kế API MSM: [superpowers/specs/2026-11-16-msm-mkhc-views-api-design.md](superpowers/specs/2026-11-16-msm-mkhc-views-api-design.md)
- Thiết kế view 5M1E: [superpowers/specs/2026-11-18-pcb-5m1e-insight-views-design.md](superpowers/specs/2026-11-18-pcb-5m1e-insight-views-design.md)

