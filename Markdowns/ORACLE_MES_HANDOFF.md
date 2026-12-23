# Oracle nhà máy → Meibook: khảo sát và thiết kế đồng bộ

**Mốc bàn giao: 16/12/2026 · Nội bộ · Đã áp dụng Dev và Production, xem mục 12–13.** Mốc code tham chiếu: `1686578`. Đọc mục 1 và 8 trước khi tiếp tục. Không lưu mật khẩu, khóa, bản ghi nhân viên hay mẫu dữ liệu sản xuất trong tài liệu này. Không đưa file khảo sát thô, bản xuất hay SQLite vào Git.

**Cập nhật 17/12/2026:** Mục 12–15 ghi lịch sử, không bảo đảm checkout đang phục vụ. Máy AI ở `hungvd/dev`, không phải `main`. Cron 02:15 chỉ tạo staging Dev và đang chờ tài khoản đọc riêng. Báo cáo gần nhất có thể là lần thành công cũ.

Sau preflight Dev, dùng `scripts/meibook-python scripts/oracle_stage.py --target dev --pull-latest-dev`. Lệnh chỉ nhận báo cáo hoàn tất hôm nay theo giờ Việt Nam, không ở tương lai, và manifest tạo không quá 600 giây trước khi hoàn tất. Kiểm tra lại cả cặp nếu đã có sẵn; không đổi live. Ngày tạo batch không phải mốc nghiệp vụ. Xem thêm `ops.unavailable`, `max_observed` và mốc MMS trước khi duyệt. `--pull-dev <batch>` vẫn dành cho đợt chỉ định thủ công, không kiểm tra ngày.

## 1. Quyết định và việc cần làm tiếp

**Giữ Work Agent và SQLite như hiện nay.** Chưa xây Data Service, chưa để model truy cập Oracle, chưa thay MMS Views API. Dùng máy AI làm nơi kết nối Oracle và tạo **hai bộ snapshot riêng**. Dev kéo bản đã giảm dữ liệu qua SSH. Production dùng bản phát hành cục bộ trên chính máy AI, tạo từ Oracle, không lấy ngược SQLite của Dev. Cùng hợp đồng bảng/view và cùng mã đồng bộ, nhưng quyền, đường dẫn, dữ liệu và nhịp cập nhật độc lập.

Khi có thời gian phát triển, làm theo thứ tự:

1. Chạy khảo sát vòng 2 ở mục 8 và kiểm tra các lỗi; ưu tiên quyền đọc WMS, độ duy nhất của Lot, kiểu số và độ phủ liên kết. Chưa viết connector nếu chưa xác định được khóa.
2. Chọn một lát dữ liệu MES + WMS được chủ dữ liệu cho phép; tạo **bản thử riêng**, kiểm tra bằng SQLite tạm. Không thay file app đang dùng.
3. Kiểm thử Dev bằng câu hỏi mẫu ở mục 10. Chỉ sau nghiệm thu mới bật sync Production bằng job độc lập, có đường quay lui.
4. Bổ sung truy vết máy và vật tư; đối chiếu mã MMS sau khi xác nhận từ điển. QA/QMS là miền riêng, khảo sát trước, tích hợp sau. Chỉ cân nhắc API trực tiếp khi cần dữ liệu gần thời gian thực.

## 2. Môi trường, đường mạng và bằng chứng

| Thành phần | Đã xác minh / nguồn thông tin |
|---|---|
| Dev | `/home/jkl/Code/meiwork/services/meibook`, nhánh `dev`, `docker-compose.dev.yml`, app `meibook-web-dev`, cổng 8002. Lần thử tới Oracle báo `No route to host`; không sửa route để làm sync. |
| Server AI / Production | SSH `mkacai-prod`, `mkacai-server`, LAN `192.168.10.253`, Tailscale `100.70.111.111`. Checkout `/home/mkacai/Code/VLLM-PD`, `main`, `docker-compose.web.yml`, project `vllm-pd`, app `meibook-web`, cổng 8001. TCP tới Oracle thành công. |
| Oracle | `192.84.100.96:1522/SYSTEMPDB1` (service name, không phải SID), Oracle 21c `21.3.0.0.0`. Kết nối Thin từ server đã thành công. Khảo sát bằng schema `MES_DATA`; không mặc định đây là tài khoản chỉ đọc. |
| Driver tạm cho khảo sát | `~/Code/QA-Agent/Agent/agent/.venv/bin/python` trên server, `oracledb 26.1.0`, Thin. Khi triển khai tạo môi trường riêng cho job, không phụ thuộc vòng đời QA-Agent. |
| Vòng 1 | Trên server: `~/mes-survey.stTXcFXd/survey.py` và `metadata.json`. Đã đọc `USER_TABLES`, `USER_VIEWS`, `USER_TAB_COLUMNS`, khóa, index, synonym và `ALL_OBJECTS` lọc 6 tên WMS. Không có hàng nghiệp vụ. |
| Phân tích bổ sung 16/12 | Đã phân tích lại metadata theo nhóm cột, khóa ghép, kiểu, độ phủ bảng, và so với importer. **Chưa chạy truy vấn aggregate vòng 2** tại thời điểm viết. |

**Không nhầm phạm vi:** `USER_*` mô tả đối tượng thuộc schema hiện tại, không phải toàn PDB. `ALL_OBJECTS` chỉ chứng minh khả năng nhìn thấy; không bảo đảm `SELECT`, độ đầy đủ hay quyền sao chép sang Dev. `NUM_ROWS` là thống kê của optimizer; `LAST_ANALYZED` là lúc thu thập thống kê, không phải mốc dữ liệu. Cần kiểm tra thời gian nghiệp vụ trên từng bảng. Không dùng số liệu trang này như báo cáo sản xuất.

### Bốn schema cần phân biệt

| Schema | Miền | Bằng chứng và giới hạn |
|---|---|---|
| `MES_DATA` | MES, công đoạn, máy, vật tư, BOM và các nhóm liên quan | Đã đọc metadata chi tiết. |
| `MES_WMS` | Kho vật tư | Nhìn thấy 6/6 bảng theo danh sách cần kiểm tra. Không có nghĩa schema chỉ có sáu bảng. Chờ xác nhận quyền đọc và cấu trúc trực tiếp. |
| `MES_QMS` | QA / quản lý chất lượng | Chủ dự án xác nhận tên và miền. Chưa xác minh danh mục, quyền hay khóa trong PDB. Không đồng nhất với API jobs QMS hoặc mặc định MSM/5M1E là toàn bộ QA. |
| `MES_MMS` | Bảo trì thiết bị, độc lập với QA | Chủ dự án xác nhận. Chưa chứng minh quan hệ 1:1 giữa bảng Oracle này và các view MMS hiện dùng. Giữ đường MMS hiện tại cho tới khi đối chiếu được. |

## 3. Bản đồ MES_DATA

Có **316 bảng, 4 view, 4.373 cột trên bảng/view**, 330 index trên 226 bảng; 315 bảng có `NUM_ROWS`. 155 bảng có khóa chính, 14 có ràng buộc unique, 12 có khóa ngoại khai báo. Có 223/39/16 **dòng cột** tương ứng P/U/R, không phải số ràng buộc riêng biệt. Không có private synonym trong kết quả vòng 1. 16 dòng FK chủ yếu ở PMS, thông báo và bán hàng, không chứng minh các phép nối sản xuất dưới đây.

### 3.1. Sản xuất, thiết bị và vật tư

Số dòng dưới đây là **ước tính tại lần phân tích thống kê từng bảng**, không cộng giữa các bảng. Ý nghĩa nghiệp vụ suy ra từ cấu trúc, cần xác minh với người quản lý hệ thống.

| Bảng | NUM_ROWS | Cột và vai trò đáng chú ý |
|---|---:|---|
| `M_LOT` | 9.424 | Lot, sản phẩm, PT, phiên bản, route, trạng thái, ngày sản xuất, số PCS. Không mặc định một dòng/mã Lot. |
| `D_MAIN` | 12.139 | Bước đã ghi nhận, T1–T4, nhóm đếm P/S/B, `PROCESS_PHYSICAL_SUB`, `STAFF_ID`. Không tự cộng các nhóm đếm. |
| `D_MACHINE` | 19.775 | Bước + `MACHINE_ID` bắt buộc, `LINE_ID` và `CONFIRM_TIME_DATE` có thể rỗng. Bằng chứng ghi nhận máy, không phải khoảng chạy máy. |
| `D_LOT_INOUT_PANEL_DETAIL` | 21.444 | Lot + sản phẩm + bước + `PANEL_ID`, máy, chuyền. Dùng kiểm chứng chéo ở cấp panel. |
| `D_LOT_INOUT_SUMMARY` | 312 | Tóm tắt theo Lot/sản phẩm/bước. Cần xác nhận phạm vi. |
| `D_LOT_MOVING`, `MACHINE_RECIPE_HISTORY` | 8 / 385 | Dấu vết di chuyển và công thức máy. Không tự coi là log sản xuất hoàn chỉnh. |
| `P_MACHINE`, `P_LINE`, `P_LINE_MACHINE`, `P_PROCESS_LINE` | 165 / 58 / 129 / 189 | Máy–công đoạn, danh mục chuyền, thứ tự máy trên chuyền, công đoạn–chuyền. Là cấu hình, không chứng minh máy chạy Lot. |
| `PT_MACHINE` | 37.403 | Máy cấu hình theo PT, phiên bản, route, công đoạn, thứ tự, line. Không thay `D_MACHINE`. |
| `APIGW_MACHINE`, `APIGW_LINES`, `MACHINE_DETAIL` | 23 / 6 / 12 | Thông tin tích hợp và cấu hình; không đưa thông tin kết nối thiết bị vào Work. |
| `D_MATERIAL` | 7.378 | Bước + `MATERIAL_ID`, `MATERIAL_QTY`, `MATERIAL_LOT_ID`, `MATERIAL_LAYER`, `PROCESS_WAREHOUSE_ID`, `MATERIAL_IDENTITY_KEY`. Nguồn ưu tiên kiểm tra tiêu hao theo Lot. |
| `P_MATERIAL`, `MATERIAL_LIST` | 467 / 76 | Vật tư theo công đoạn; tên và `MATERIAL_UNIT`. Chưa biết độ phủ danh mục. |
| `PT_MATERIAL` | 18.123 | Vật tư cấu hình theo PT, phiên bản và bước; còn phân biệt lớp, mô tả. |
| `M_PRODUCT`, `PT_LIST`, `ROUTE_DETAIL` | 2.187 / 3.450 / 71.906 | Sản phẩm–PT–phiên bản, route, thứ tự thiết kế của công đoạn. |
| `BOM_DATA`, `BOM_GENERAL_DATA`, `BOM_MANAGER` | 8.895 / 938 / 699 | Định mức theo `PRODUCT_ID`, `CODE`, `VERSION`, `LAYER`, `QTY_USE`; quản lý phiên bản và `APPROVED_VERSION`. Chưa xác nhận CODE là vật tư hay cách chọn bản hiệu lực. |
| `D_ERROR`, `P_ERROR` | 1.479 / 2.148 | Lỗi theo bước, thời điểm, số lượng; danh mục lỗi Việt/Nhật. Đối chiếu theo mã lỗi, công đoạn và loại lỗi. |
| `D_PARAMETER`, `D_CHECKSHEET` | 15.684 / 9.614 | Tham số và phiếu kiểm theo bước. `STAFF_ID` không mặc nhiên là mã HR. |
| `M_LOT_HISTORY`, `M_LOT_STATUS` | 35.767 / 1.401 | Lịch sử Lot và trạng thái theo bước; xem `IS_VALID`, thời gian và quy tắc cập nhật. |
| `M_LOT_SPLIT`, `M_LOT_SPLIT_MERGE_DETAIL` | 333 / 571 | Lot cha/con, tách–gộp. Không cộng cả cha và con. |
| `D_WIP`, `D_LOT_ABNORMAL_REPORT` | 267.510 / 453 | WIP theo thời điểm, báo cáo bất thường. Không xem mọi lần ghi nhận WIP là tồn hiện tại. |
| `M_INVENTORY_DETAIL`, `M_INVENTORY_PRODUCT` | 12.207 / 3.152 | Kiểm kê theo Lot/sản phẩm, không đồng nhất với kho vật tư WMS. |

Bốn view: `VW_INVENTORY`, `VW_PRESENT_EXISTENCE`, `VW_EXPIRED_INVENTORY` có các trường liên quan `LOT_ID`, `PRODUCT_ID`, `SHEET`, `M2`, `PRODUCTION_DATE`, `EXPIRATION_DATE`; `VW_SHIPMENT_CLEAN` có `ORDER_ID`, `SHIPMENT_ID`, `PRODUCT_ID`, `SHIP_DATE`, `SHIP_QTY`. Cần xác nhận loại tồn, trạng thái, cách tính hạn và phạm vi nhà máy trước khi đưa vào trả lời.

Các nhóm để khảo sát sau: `EMAP_*` (29 bảng), `EMAPPING_*` (8) về kiểm tra/lỗi; `PP_*` (15) dự báo, kế hoạch, mua vật tư; `SLM_*` (33) đơn hàng và bán hàng; `OK2SHIP_*` (17) điều kiện xuất hàng; `PMS_*` (20) dự án; `CAP_*`, `FLOW_*`, `RECIPE_*`. Không sync toàn bộ schema. Không dùng tài khoản, log, cấu hình gateway, bảng thử/backup, thông tin khách hàng, tên người hay ghi chú tự do trong bộ dữ liệu mặc định.

### 3.2. Khóa nối và điểm dễ sai

```text
M_LOT → D_MAIN (xác định đúng Lot + route, kiểm tra PT/phiên bản)
          ├─ K → D_MACHINE → MACHINE_ID ⇢ MMS Views / MES_MMS
          ├─ K → D_MATERIAL → MATERIAL_ID ⇢ MES_WMS.PW_CURRENT_ITEM.ITEM_CODE
          ├─ K → D_ERROR → P_ERROR
          └─ K → D_LOT_INOUT_PANEL_DETAIL → MACHINE_ID + LINE_ID + PANEL_ID
K = (LOT_ID, ROUTE_ID, PROCESS_ID, PROCESS_ORDER)
⇢ = liên kết ứng viên, chưa được chứng minh bằng dữ liệu Oracle
```

- PK `M_LOT` gồm `PRODUCT_ID, LOT_ID, PT_ID, PT_VERSION_ID, ROUTE_ID`. SQLite hiện ép `lot_id UNIQUE` và `source_id UNIQUE`. Kiểm tra trùng cả `LOT_ID`, `(LOT_ID, ROUTE_ID)` và ID nguồn trước khi ghi. Nếu trùng, dừng bản dựng; không lấy dòng đầu, tự gộp hoặc ghi đè.
- `D_MAIN` có PK K. 12 bảng có đủ K, gồm cả `D_MAIN_TEST` phải loại. `D_MACHINE`, `D_MATERIAL`, `D_ERROR` có index theo Lot nhưng không có FK nghiệp vụ chứng minh cardinality. Nếu một bước có 2 máy, 3 vật tư, 4 dòng lỗi thì JOIN thẳng có thể tạo 24 dòng. Tổng hợp từng nguồn về K trước; khi cần chi tiết dùng danh sách con hoặc `EXISTS`, không gán từng vật tư cho từng máy nếu chỉ biết chung bước.
- `PROCESS_ORDER` là `VARCHAR2(50)` ở D_MAIN, `VARCHAR2(20)` ở ba bảng con; SQLite dùng số nguyên. Giữ cả mã gốc, kiểm tra ký tự không phải số, số 0 đầu, xung đột sau chuẩn hóa. `M_LOT.PRODUCE_DATE` là chuỗi; không sắp xếp như ngày trước khi kiểm định. Mốc xác nhận máy, mốc làm việc T1–T4 và thời gian dừng MMS là các khái niệm khác nhau. Không gán nguyên nhân từ trùng thời gian.
- `D_MATERIAL.MATERIAL_QTY`, `PT_MATERIAL.MATERIAL_QTY`, `BOM_DATA.QTY_USE` là chuỗi (2.000/500/2.000). Chỉ parse sau khi chốt dấu thập phân, sentinel, đơn vị và hệ số quy đổi; giữ lỗi riêng, không thay bằng 0. `BOM_MANAGER.APPROVED_VERSION` là chuỗi trong khi `BOM_DATA.VERSION` là số. Không lấy MAX(version) làm bản duyệt.
- Trong 316 bảng có 63 bảng chứa `LOT_ID`, 63 chứa `PROCESS_ID`, 66 chứa `PRODUCT_ID`, 25 chứa `MACHINE_ID`, 8 chứa `LINE_ID`, 4 chứa `MATERIAL_ID`. Chỉ `D_MACHINE` và `D_LOT_INOUT_PANEL_DETAIL` cùng có Lot, máy và line. Không có bảng nào cùng có `MACHINE_ID` và `MATERIAL_ID` hoặc cùng `PRODUCT_ID` và `MATERIAL_ID`. `PROCESS_WAREHOUSE_ID` chỉ thấy ở `D_MATERIAL`. Đây là lý do không nên tự nối theo tên cột.
- HR: `STAFF_ID` xuất hiện ở D_MAIN, D_CHECKSHEET, D_PARAMETER và một bảng test. `USER_ID` ở 64 bảng có thể là tài khoản thao tác. Không thấy `EMPLOYEE_ID` hoặc `DEPARTMENT_CODE`. Không lấy tên hay thông tin cá nhân để dò; nếu được duyệt chỉ so độ phủ mã tại nguồn, báo tỷ lệ tổng hợp.

## 4. WMS, MMS và QA: đường nối ưu tiên

| Kiểm tra | Đích dự kiến | Điều kiện sử dụng |
|---|---|---|
| Vật tư ghi nhận theo bước | `D_MATERIAL.MATERIAL_ID` ↔ `PW_CURRENT_ITEM.ITEM_CODE` | Kiểm tra mã, đơn vị và kho; **không** thay bằng mã sản phẩm MES. |
| Lot vật tư | `D_MATERIAL.MATERIAL_LOT_ID` ↔ `PW_TRANS_DETAIL.ITEM_LOT_ID` | Kiểm tra kèm mã vật tư và phạm vi kho; không nhầm Lot sản xuất. |
| Công đoạn kho | `D_MATERIAL.PROCESS_WAREHOUSE_ID` ↔ `PW_PROCESS.PROCESS_ID`; `D_MAIN.PROCESS_PHYSICAL_SUB` ↔ `PW_PROCESS.PROCESS_PHYSICAL_ID` | Chỉ là giả thuyết; đo tỷ lệ và quan hệ một–nhiều. |
| Định mức | `BOM_DATA.CODE` ↔ `PW_CURRENT_ITEM.ITEM_CODE` | Kiểm tra TYPE, phiên bản, đơn vị và lớp vật liệu. |
| Máy thực hiện | `D_MACHINE.MACHINE_ID` ↔ MMS `machine_id` | Đo giao mã, loại máy, line, phạm vi, kỳ ngày; nếu mã trùng nhưng khác nhà máy thì không ghép. |
| Chất lượng | `MES_QMS` ↔ Lot, bước, máy, mã lỗi | Chờ danh sách bảng và quyền. Không coi lỗi MES tự động là hồ sơ QA. |

WMS có sáu bảng được nhìn thấy: `PW_CURRENT_ITEM` (tồn theo kho/mã), `PW_PROCESS` (danh mục), `PW_SNAPSHORT` (tên viết đúng như nguồn, lịch sử), `PW_TRANSACTION`, `PW_TRANSACTION_DEFINE`, `PW_TRANS_DETAIL` (nhật ký). Đường cũ: `M_LOT.LOT_ID → PW_TRANS_DETAIL.LOT_ID → TRANS_ID → PW_TRANSACTION.ITEM_CODE → PW_CURRENT_ITEM`. **Oracle dùng `LOT_ID`; SQLite chuẩn hóa thành `production_lot_id`**. Dòng raw không chứng minh giao dịch hoàn thành hay vật tư đã tiêu hao. Không cộng tồn hiện tại với snapshot lịch sử.

Bằng chứng cũ trên Dev, **không phải số liệu Oracle hiện tại**: 10 Lot chung qua nhật ký, 0 mã trùng khi so trực tiếp `MES.product_id ↔ WMS.item_code`; 11/17 mã MMS tháng 10–11/2026 trùng mã WMS. Xem [khảo sát MMS](MMS_SCHEMA_SURVEY.md). MMS đã có 11 tool chỉ đọc trên Dev và Production qua Views API. Lần kiểm tra gần nhất mốc MMS là 11/12/2026, vật tư theo **tháng**, dừng máy theo ngày, trạng thái có thể null. Không gán vật tư tháng cho một tuần. Không dùng Oracle MMS thay thế API trước khi chứng minh cùng phạm vi và ý nghĩa.

## 5. Khoảng cách giữa Oracle và Meibook hiện tại

- [Importer MES](../scripts/import_mes_database.py), [schema MES](../database/schema/mes.sql): `M_LOT`, `D_ERROR`, `P_ERROR`, tùy chọn `D_MAIN`. `M_LOT` Oracle có 32 cột, danh sách importer có 31, dư `NOTE` và thứ tự khác; ba bảng còn lại khớp tên/thứ tự (19, 16, 34). Dùng danh sách cột tường minh, không `SELECT *`, không ghép theo vị trí. D_MAIN hiện không đưa STAFF_ID/STAFF_NAME vào SQLite chuẩn hóa. `D_MACHINE` và `D_MATERIAL` **chưa có** trong bộ import.
- [Importer WMS](../scripts/import_mes_wms.py), [schema WMS](../database/schema/mes_wms.sql), [hợp đồng WMS](../src/integrations/mes_wms_contract.py): tái sử dụng chuẩn hóa và kiểm tra `CURRENT_BALANCE`, `LEGACY_ARCHIVE`, `RAW_TRANSACTION_AUDIT`. Các importer hiện đọc SQL INSERT, **không nhận kết nối Oracle**. Không tạo file SQL bằng cách nội suy văn bản; tách khâu đọc và nạp hàng chuẩn hóa khi bắt đầu triển khai.
- [Điều phối Work](../src/api/work_agent.py), [chọn mẫu](../src/api/work_sample.py), [đối chiếu](../src/api/work_links.py), [kế hoạch Lot](../src/api/work_plan.py), [MMS](../src/api/work_mms.py). Hiện Lot và máy mẫu được chọn **độc lập**. Giữ cảnh báo này đến khi có dữ liệu D_MACHINE đã kiểm tra. HR vẫn là danh bạ riêng.
- Dev có SQLite MES và WMS; Production có MES cũ (mốc import 25/06/2026, thiếu `process_steps` và view tiến độ), WMS đã bật cờ nhưng thiếu file. Web và MMS đã bật. `database/schema/` là DDL, không phải dữ liệu. Các bản xuất SQL cũ không tìm thấy trên phân vùng Linux Dev đã kiểm tra.

## 6. Thiết kế đường sync qua server AI — chưa chạy

```text
Oracle SYSTEMPDB1 (nguồn, tài khoản chỉ đọc được DBA cấp)
                      │ SELECT theo danh sách cho phép
                      ▼
Server AI: job riêng, ngoài tiến trình Meibook và ngoài checkout Git
          ├─ build dev/<batch>/   → gói Dev giảm dữ liệu → SSH pull → Dev/staging → Dev/current
          └─ build prod/<batch>/  → kiểm tra độc lập tại server → Prod/staging → Prod/current

Work Dev  → SQLite Dev  + MMS Views API      (không cần mật khẩu Oracle)
Work Prod → SQLite Prod + MMS Views API      (không truy cập dữ liệu hoặc file của Dev)
```

### 6.1. Trích xuất tại server

1. Xin quyền chỉ đọc đúng bảng/view và quyền xuất sang từng môi trường. Không dùng tài khoản chủ schema cho cron. Dùng secret riêng trên server, không đưa vào repo, CLI, prompt hay máy Dev. Không mở cổng Oracle ra LAN, không cần reverse tunnel hoặc thêm Agent LLM.
2. Đề xuất thư mục server ngoài Git: `~/meibook-sync/{jobs,staging,export-dev,release-prod}`. Mỗi job có khóa chống chạy trùng, ID đợt theo UTC, timeout, log chỉ thống kê. Xử lý riêng Dev và Prod; Dev chỉ được đọc `export-dev`, không có quyền đọc `release-prod`, `.env` hoặc thư mục app Production.
3. Thử thủ công một kỳ nhỏ. Mỗi đợt dùng cùng phiên Oracle với `SET TRANSACTION READ ONLY` trước SELECT đầu tiên, đọc tuần tự theo lô bằng `fetchmany`, giới hạn thời gian và số hàng. Tách quyền và lọc tại nguồn. Không tự chạy DDL/DML, không dùng DB link. Nếu snapshot quá dài/ORA-01555, hủy batch và giữ bản tốt trước. Nếu Oracle và MMS khác thời điểm thì hiện hai mốc riêng.
4. Bản Dev mặc định dùng dữ liệu tổng hợp hoặc tập đã được duyệt, bỏ danh tính, thông tin khách hàng, ghi chú và đường dẫn. Khi cần giả danh mã, giữ ánh xạ ổn định giữa MES/WMS trong cùng bộ; phải giả danh tương ứng cho mẫu MMS nếu muốn kiểm thử nối. Không tự xuất toàn bộ dữ liệu doanh nghiệp.
5. Xây file mới `mes.sqlite`, `mes_wms.sqlite` ở staging. Đợt đầu chỉ tái tạo hợp đồng hiện có; thêm bảng `lot_machines` và `lot_materials` cùng view đọc có giới hạn trong phiên bản schema kế tiếp. Không ép một máy/một vật tư trên một bước. Đối chiếu **tên cột, nullability, khóa, loại dữ liệu** trước khi nạp.
6. Tạo `manifest.json` không có secret: `batch_id`, `target`, `schema_version`, `contract_version`, `extracted_at_utc`, múi giờ nguồn, mốc nghiệp vụ từng bảng, số hàng, lỗi/NULL/trùng, kích thước, SHA-256 từng file, trạng thái kiểm tra. Đóng SQLite, checkpoint nếu dùng WAL; không copy nóng `-wal`/`-shm`. Chỉ công bố batch hoàn chỉnh sau kiểm tra.

### 6.2. Dev kéo dữ liệu, Production dùng cục bộ

- **Dev:** dùng SSH/SFTP/rsync với tài khoản giới hạn chỉ đọc gói Dev, kéo batch cụ thể vào `data/staging/<batch>/` trên máy Dev. Kiểm tra `target=dev`, manifest, hash và schema trước khi mở. Không tải DB trực tiếp từ thư mục `data/` của app Production. Không ghi vào file đang phục vụ.
- **Production:** job trên máy AI tạo batch `target=prod` trực tiếp từ nguồn được duyệt, không chuyển qua Dev. Cùng code đã review trên `main`. Không để `git pull` tự đổi database. Mật khẩu nhân viên, session, Gmail, QA survey, tài liệu và Qdrant không thuộc sync.
- **Công bố:** giữ nguyên tên `MES_DATABASE_PATH=/app/data/mes.sqlite`, `MES_WMS_DATABASE_PATH=/app/data/mes_wms.sqlite` trong MVP. Dừng nhận truy vấn trong cửa sổ bảo trì, sao lưu cặp file cũ, đổi tên file staging trên cùng filesystem, kiểm tra đủ hai file và đúng batch rồi mới cho app đọc lại. Hai lần rename riêng **không** phải một giao dịch; nếu một bước lỗi phải trả lại cả cặp. Về sau có thể chuyển sang thư mục theo phiên bản với con trỏ `current`, ghim một batch cho cả request.
- **Tần suất:** ban đầu chạy thủ công. Chỉ sau khi đo tải và thống nhất với DBA mới lập lịch, ví dụ mỗi đêm. Chỉ chuyển sang incremental nếu chứng minh được watermark cập nhật, xóa, đổi mã và sự kiện đến muộn. `LAST_ANALYZED` không phải watermark. Hết hạn hoặc sync lỗi: giữ bản tốt, hiển thị tuổi dữ liệu và nguồn thiếu; không trả số 0 thay cho thiếu dữ liệu.
- **Khi phát triển xong:** test code/schema mới trên `dev`; phát hành source và schema qua Git sang `main` khi được duyệt; tạo lại snapshot Prod riêng theo phiên bản tương thích. Khi rollback phải ghép đúng phiên bản code và snapshot. Nếu chỉ cập nhật dữ liệu, không cần merge Git. Trước mọi thay đổi trạng thái kiểm tra đúng checkout, branch, Compose, project, container, port và mount theo `AGENTS.md`.

## 7. Ràng buộc vận hành

- Server AI còn chạy vLLM và Meibook Production; không dùng GPU cho sync. Giới hạn CPU, RAM, timeout và I/O, chạy ngoài giờ. Không cài driver vào container đang chạy chỉ để khảo sát.
- App Production hiện dùng GPU, có cơ chế giữ cache và tệp override CPU dự phòng. Không recreate LiteLLM/Qdrant để sync SQLite. Chỉ restart app liên quan khi cần nạp lại schema/cache và đã có phép.
- Quản lý thông tin kết nối bằng kênh riêng; đổi mật khẩu đã từng chia sẻ trong chat. Không gửi dữ liệu thô, schema nhạy cảm, tên người, mã Lot/máy lên web. Rà lại phạm vi dữ liệu được phép qua model cloud trước khi mở miền mới.

## 8. Khảo sát trực tiếp vòng 2 — đã chuẩn bị, chờ người vận hành chạy

File `~/mes-survey.stTXcFXd/survey2.py` nằm riêng trên máy AI. SHA-256 đã đối chiếu: `0cbac83c11e09c49d05f883e8fbe4be80314b25575dbc0b51533c9224606a5f0`. Đã kiểm tra cú pháp, chưa xác nhận kết quả SQL. Chạy từ terminal Dev khi được phép, nên chọn lúc ít tải:

```bash
ssh -t mkacai-prod '~/Code/QA-Agent/Agent/agent/.venv/bin/python -I ~/mes-survey.stTXcFXd/survey2.py'
```

Nhập mật khẩu tại prompt ẩn, không dán vào chat. Script dùng transaction chỉ đọc, giới hạn 12 giây/mỗi lần gọi DB và ngừng bắt đầu phép kiểm tra mới sau khoảng 180 giây. Có phép COUNT, DISTINCT và GROUP BY có thể quét bảng. Không coi đây là giới hạn tổng tài nguyên Oracle. Kết quả tạo mới `~/mes-survey.stTXcFXd/aggregate-v2.json`, không ghi đè; không xuất dòng chi tiết. Thư mục tạm trên server không phải công cụ vận hành lâu dài.

| Mục báo cáo | Cách dùng khi tiếp tục |
|---|---|
| `errors` | Đọc trước. Một phép lỗi/timeout là chưa xác minh, không phải bảng trống. |
| `visible_objects`, `keys_and_types` | Danh mục nhìn thấy theo owner MES_WMS, MES_QMS, MES_MMS và cột ứng viên. Không có kết quả không đồng nghĩa schema không tồn tại. |
| `read_PW_*` | SELECT giới hạn 1 hàng rồi đếm. Query thành công dù trả 0 vẫn chứng minh đọc được trong phiên đó. |
| `profile_*` | COUNT, số mốc có dữ liệu, MAX của cột chỉ định. Xác minh kiểu timestamp trước khi diễn giải MAX; EDIT_DATE không phải ngày sản xuất. |
| `lot_uniqueness`, `duplicates_*`, `coverage_*`, `step_join_risk`, `step_types` | Đếm trùng, độ phủ theo Lot + route, số bước có nhiều máy/vật tư, nguy cơ nhân dòng, kiểm tra thứ tự dạng chữ. |
| `overlap_*` | Số mã phân biệt bên trái, số trùng chính xác, số bên phải. Không tự ép kiểu bỏ số 0 đầu; kiểm tra kiểu hai cột và đối chiếu master trước khi kết luận. |

**Chưa đo trong script:** giao mã với MMS Views API và HR SQLite, các quan hệ trực tiếp sang bảng QA/MMS chưa biết tên, thẩm định thời gian/đơn vị. Sau khi biết tên bảng và có quyền, thực hiện tại server bằng bộ so khớp giới hạn, chỉ báo số lượng giao/hai chiều; không trả danh sách mã. Với HR cần phê duyệt riêng. Không ghi kết quả nhân sự chi tiết vào tài liệu.

## 9. Điều kiện chặn phát hành

- Thiếu quyền đọc, sai owner, sai site, thiếu bảng bắt buộc, schema drift, trùng khóa đích, đơn vị chưa xác minh cho KPI, hoặc nguồn trống bất thường → không tự thay snapshot tốt. Có thể dùng riêng miền đã xác minh nếu app hiển thị rõ miền thiếu và không nối chéo các batch khác nhau.
- Chạy `PRAGMA integrity_check`, `PRAGMA foreign_key_check`, validator WMS `validate_snapshot()` và kiểm tra hợp đồng `validate_snapshot_connection()`. So sánh số hàng lọc, orphan, tỷ lệ NULL, mã không khớp, mốc dữ liệu và tổng độc lập từng nguồn trước/sau nối. Không nhân số lượng khi một Lot có nhiều máy và vật tư.
- Kiểm tra importer cũ: MES không có `--dry-run`, phải dựng đích tạm; WMS có `--dry-run` và `--validate-snapshot`. Không chạy importer mặc định trỏ file đang phục vụ. Không chạy nguyên SQL dump vào Oracle.

## 10. Checklist cho phiên tiếp theo

- [ ] Phân tích `aggregate-v2.json`, điền kết quả tổng hợp vào tài liệu này, ghi rõ ngày và truy vấn thất bại.
- [ ] DBA xác nhận tài khoản read-only, quyền xuất Dev, phạm vi nhà máy, định nghĩa T1–T4, `CONFIRM_TIME_DATE`, đơn vị, mã vật tư và phiên bản BOM.
- [ ] Chuẩn bị fixture giả: Lot có hai route, nhiều máy, nhiều vật tư, lỗi trùng bước, mã 0 đầu, lượng dạng chữ, trạng thái rỗng, nguồn offline.
- [ ] Pilot MES + WMS trong staging, xác nhận batch/rollback và thử trên Dev. Test tự động: `scripts/meibook-python -m pytest tests/test_work*.py tests/test_mes_database.py tests/test_mes_wms_database.py tests/test_import_mes_wms.py -q`; chạy `scripts/harness-check.sh full` trước review.
- [ ] Câu nghiệm thu: “Lot này thực hiện trên máy nào, theo bằng chứng nào?”, “Vật tư nào thực sự ghi nhận cho bước đó, khác BOM thế nào?”, “Thời điểm dừng MMS có giao với khoảng thực hiện không?”, “Nếu WMS thiếu, phần nào vẫn trả lời được?”. Chỉ kết luận ảnh hưởng khi có bằng chứng và quy tắc nghiệp vụ.
- [ ] Sau khi được duyệt mới chạy riêng job Production, kiểm thử đọc và xác minh Work trên server. Không commit dữ liệu, không chuyển runtime từ Dev lên Production.

**Lệnh giao việc để tiếp tục:** “Đọc `Markdowns/ORACLE_MES_HANDOFF.md`, kiểm tra kết quả khảo sát vòng 2 trên máy AI, báo các điều kiện chưa đạt rồi thiết kế thử nghiệm sync MES/WMS vào staging Dev. Chưa thay DB đang chạy.”

## 11. Kết quả vòng 2 và công cụ pilot (16/12/2026, tối)

Nguồn: `~/mes-survey.stTXcFXd/aggregate-v2.json` trên máy AI, chỉ số tổng hợp. Đồng hồ DB `+00:00`, session `+07:00`.

| Kiểm tra | Kết quả |
|---|---|
| Đối tượng nhìn thấy | `MES_WMS` 86 bảng, `MES_QMS` 62, `MES_MMS` 30 (đếm theo `ALL_OBJECTS`, chưa phải quyền đọc từng bảng QMS/MMS). |
| Quyền đọc WMS | Đọc được cả 6 bảng `PW_*`. |
| Dòng / mốc | `M_LOT` 9.473 (TIME_UPDATE chỉ 194 dòng có giá trị); `D_MAIN` 12.242, T4 mới nhất 16/12; `D_MACHINE` 18.494; `D_MATERIAL` 7.580 (EDIT_DATE trống toàn bộ); `D_ERROR` 1.495; `PW_CURRENT_ITEM` 25.884, cập nhật 16/12; `PW_PROCESS` 325; `PW_SNAPSHORT` 5.333, mới nhất 03/02/2026. |
| Khóa | `LOT_ID` duy nhất trong `M_LOT` (9.473/9.473); không trùng ID ở D_MAIN/D_MACHINE/D_MATERIAL; `PW_CURRENT_ITEM` không trùng (PROCESS_ID, ITEM_CODE). `PROCESS_ORDER` toàn số. |
| Độ phủ theo Lot+route | Có công đoạn 2.430/9.473; có máy 798; có vật tư 1.480. Bước có máy 3.892/12.242, có vật tư 3.158; 328 bước vừa nhiều máy vừa nhiều vật tư; JOIN thẳng sinh 32.620 dòng → bắt buộc tổng hợp riêng. |
| Nhân sự | `STAFF_ID` có ở 12.038 bước, 40 mã khác nhau — **không đưa vào snapshot**. |
| Thất bại | `PW_TRANSACTION`, `PW_TRANS_DETAIL` timeout 12 s (DPY-4024); 8 phép giao mã lỗi SQL ORA-00937 của script khảo sát. Chưa có số giao mã trên Oracle. |
| MMS/QMS | `MES_MMS.MACHINE.MACHINE_ID` VARCHAR2(20) NOT NULL; MMS còn `MT_TASK`, `MT_WORK_ORDER`, `MO_*` theo máy, `MT_MATERIALS`/`PR_MATERIAL` theo vật tư. QMS có `MSM_MACHINE`, `MSA_MACHINE`, `CS_*` theo máy/bộ phận. |

**Công cụ pilot đã có (chưa thay DB đang chạy):** [`scripts/oracle_stage.py`](../scripts/oracle_stage.py), test [`tests/test_oracle_stage.py`](../tests/test_oracle_stage.py).

- Đọc 8 bảng bằng danh sách cột cố định, `SET TRANSACTION READ ONLY`, `fetchmany`, trần 50.000 dòng/bảng, 180 s/batch. Bỏ `USER_ID`, `STAFF_*`, `NOTE`, đơn hàng; không đọc nhật ký giao dịch WMS (đang timeout).
- Dựng `mes.sqlite` (schema hiện hành + bảng mới `lot_machines`, `lot_materials`) và `mes_wms.sqlite` (hợp đồng v4) trong thư mục tạm; chặn khi trùng khóa, lượng tồn không phải số thập phân dương rõ ràng, thiếu mốc tồn hoặc khóa bước.
- WMS ghi `source_schema=MES_WMS`, `plant_id=UNCONFIRMED`; validator app mặc định **từ chối** bộ này (cần xác nhận nhà máy trước khi cho Work đọc). Chỉ `oracle_stage=True` mới chấp nhận.
- Manifest gắn `target` dev/prod, SHA-256 từng file và vân tay nguồn; Dev kéo qua `scp` vào `data/staging/oracle/<batch>/`, xác minh trước khi đổi tên, từ chối batch prod và tên batch bất thường.
- Kiểm chứng: 10 test staging; vòng SSH hai chiều bằng dữ liệu tổng hợp; `harness-check.sh full` 1.339 backend + 176 frontend đạt.

**Chạy thật (cần người vận hành nhập tài khoản Oracle, không lưu mật khẩu):**

```bash
ssh -t mkacai-prod '~/Code/QA-Agent/Agent/agent/.venv/bin/python -I ~/mes-survey.stTXcFXd/pilot-01/scripts/oracle_stage.py --target dev --pilot'
scripts/meibook-python scripts/oracle_stage.py --target dev --pull-dev <batch>
```

Còn chặn trước khi đưa vào app: xác nhận nhà máy cho `MES_WMS` (code hiện gắn `MKHC`), quyền xuất dữ liệu sang Dev, nghĩa của `TIME_UPDATE` thưa ở `M_LOT`, đơn vị vật tư, và cách công bố cặp file có backup/rollback. Work chưa đọc `lot_machines`/`lot_materials`.

## 12. Đã áp dụng Dev sau xác nhận MKHC

- Batch `15ad19f487a1489eae4dd3889689e279`, sao lưu hai DB cũ trong `data/backup-oracle-15ad19f487a1489eae4dd3889689e279/`. Khôi phục khi app dừng bằng cách trả lại cả hai file rồi khởi động và kiểm tra sức khỏe, không trộn batch.
- Chủ dự án xác nhận `MES_WMS` là MKHC. `--prepare-mkhc` chỉ tạo bản sao `release-<batch>`; không sửa gốc. 54 mã vật tư trùng, 22 mã kho trùng, không thấy mã physical chung. 575 Lot hiển thị có vật tư trùng tồn, 573 có công đoạn. Không khẳng định nguyên nhân hoặc tiêu hao. 2.974 dòng tồn chưa có danh mục công đoạn khớp. Không có audit/legacy trong bản này.
- Khi `RAW_TRANSACTION_AUDIT` không có, Work đối chiếu theo Lot+route với D_MATERIAL và WMS cùng batch, không dùng product_id. Sử dụng MMS Views API độc lập. Đã kiểm tra runtime Dev sau chuyển đổi. Production cần bộ riêng. Script pilot-01 trên máy AI vẫn cấu hình kết nối cũ; code repo dùng `MES_ORACLE_DSN` từ môi trường server.

## 13. Production đã chuyển đổi 16/12/2026

Batch riêng `c3dead9925b24ae39edd04eae5ad28fa`, server `main` tại `dc9256d`. Backup `data/backup-oracle-c3dead9925b24ae39edd04eae5ad28fa/` có MES cũ và dấu `WMS-was-absent`. Nếu cần rollback sau khi được phép: dừng app, cất cả cặp mới, khôi phục MES cũ và trạng thái không có WMS, start app, kiểm tra lại. Không lấy file từ Dev. Cả hai app healthy, WMS READY. Smoke Work Production kiểm tra được Lot, vật tư, tồn và phản hồi API MMS. Không có đồng bộ định kỳ.

## 14. P0–P2 Dev, chưa triển khai main (16/12/2026)

- Đã đo 33 mã trùng chính xác giữa 531 mã máy MES và 191 mã trong MMS Views; 333 Lot qua view có mã chung. Không xác minh máy vật lý hay thời gian chạy. Work chọn mẫu ưu tiên cùng mã, báo độc lập nếu không khớp. Đường explicit dùng 1 mã ứng viên, không tự kết luận nguyên nhân. Smoke Dev trả 6 dòng tồn, trạng thái máy PARTIAL, không thấy dừng máy 7 ngày.
- Hai công cụ chỉ dành cho nhân viên: `factory_lot_report`, `factory_stock_scenario`. Hiện báo cáo có máy và vật tư MES, tồn nếu khớp cả kho và mã. Mã MSM/MSA không chứng minh đạt chuẩn. Tồn chỉ dự phóng theo nhu cầu cố định được cấp, 1–365 ngày, một mã tại một kho, đơn vị trùng danh mục MES, không suy có hàng sắp nhập.
- Phần mở rộng chờ pilot. Chỉ metadata phiên bản kế hoạch, không lấy CLOB. WIP theo CREATE_DATE và nhật ký theo TRANS_DATE 7 ngày, nhật ký đòi index đầu TRANS_DATE/TRANS_ID. Mất nguồn, quá timeout hoặc vượt 50.000 dòng: bỏ riêng phần đó và ghi nguyên nhân. Không dùng `[]` hay `null` thay bằng số 0. Định mức theo APPROVED_VERSION hiện tại, không suy bản hiệu lực lúc sản xuất. Không thay chế độ audit WMS toàn lịch sử.
- Trên server AI: thư mục `~/meibook-sync/ops-v1` ngoài repo. Cron 02:15 giờ Việt Nam chỉ dựng staging Dev, không kéo tự động, không ghi Production, không đổi dữ liệu live. Nếu thiếu `~/meibook-sync/reader.json`, log `WAITING_FOR_READER`. Tài khoản đọc riêng được DBA cấp, không dùng tài khoản chủ schema. Cấu hình là JSON 0600 nằm ngoài Git, chứa mật khẩu dạng rõ, chỉ bật nếu chính sách cho phép. Không tự xoá batch; kiểm tra dung lượng định kỳ, job dừng khi còn dưới 2 GiB.

```bash
# Pilot nhập DSN host:port/service, username, password tại prompt. Không lưu khóa.
ssh -t mkacai-prod '~/Code/QA-Agent/Agent/agent/.venv/bin/python -I ~/meibook-sync/ops-v1/scripts/oracle_ops.py --pilot'
# Sau khi được cấp riêng reader và được duyệt lưu credential trên server:
ssh -t mkacai-prod '~/Code/QA-Agent/Agent/agent/.venv/bin/python -I ~/meibook-sync/ops-v1/scripts/oracle_ops.py --configure-reader'
ssh mkacai-prod 'cd ~/meibook-sync && cat last-nightly.log && jq . latest-dev-report.json'
# Khi đã có batch mới, kiểm tra thời gian và mã đợt trước khi kéo; không tự đổi live.
scripts/meibook-python scripts/oracle_stage.py --target dev --pull-dev BATCH_ID
```

Kiểm tra `ops.unavailable`, `ops.rows`, `metrics`, timestamp. Lỗi job có thể để lại báo cáo thành công của hôm trước. Kết quả mở rộng hiện chỉ kiểm thử bằng fixture tổng hợp. Không dùng riêng batch Dev để phục vụ main.

## 15. Pilot mở rộng đã áp dụng Dev — 16/12/2026 23:23 UTC+7 (mốc trích xuất)

Batch `be50467e8c894940b3ca094b7ff6903e`, backup `data/backup-oracle-be50467e8c894940b3ca094b7ff6903e/` chứa cả cặp trước đó. Muốn rollback: dừng app Dev sau preflight, khôi phục cả cặp cũ, khởi động và kiểm tra sức khỏe. Không thay Production.

- 9.091 dòng BOM, 711 bản quản lý phiên bản, 654 sản phẩm khớp bản duyệt; 3.164/3.270 Lot hiển thị có BOM khớp, 654 Lot có cả mã vật tư ghi nhận trùng BOM. Có 5 bản kế hoạch khớp 113 Lot, không đọc CLOB. Trong 76 dòng danh mục đơn vị có 15 mã trùng tồn có đơn vị. Đã thử phép dự phóng với nhu cầu giả định, không xác minh UOM WMS.
- Oracle MMS chỉ trả 2 mã, QA MSM/MSA 35/18 mã, không trùng máy của Lot hiển thị. MMS Views riêng vẫn có giao mã. WIP theo CREATE_DATE 7 ngày không có dòng, không khẳng định hết WIP. Nhật ký kho không trích do `index_not_confirmed`. Kiểm tra với DBA index theo TRANS_DATE và TRANS_ID, phạm vi site/alias máy và khóa QA.
- Health sau start đạt; Work qua backend lấy được tồn và máy trùng MMS Views, trạng thái PARTIAL, downtime NOT_FOUND. Không gọi LLM. Cron không tự đưa batch mới vào live.
