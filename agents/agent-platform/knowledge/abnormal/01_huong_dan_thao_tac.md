---
id: 01_huong_dan_thao_tac
title: Hướng dẫn thao tác hệ thống bất thường
aliases: [huong dan thao tac, cach tao moi, tim kiem bao cao, sua bao cao, phan quyen o nhap, cell_id_grant_list, mo truc tiep formid, nut cong, nut but vang]
url: /ABNORMAL/AB_PRODUCT_MKHC
chat: read
tools: [lookup_form, get_form_detail]
verified_at: 2026-11-07
---

# Hướng Dẫn Thao Tác Hệ Thống Quản Lý Bất Thường (Abnormal System)

## 1. Thông Tin Truy Cập & Phân Hệ

- **Địa chỉ Web UI:** `http://192.86.0.226:1122`
- **Địa chỉ Backend API:** `http://192.86.0.226:1123`
- **Tài khoản tra cứu chuẩn:** `viewer` / `123456` (Chế độ xem `onlyView = true`).

### Các phân hệ chính
1. **Bất thường Sản phẩm (AB_PRODUCT_MKHC):**
   - URL: `http://192.86.0.226:1122/ABNORMAL/AB_PRODUCT_MKHC`
   - Mã biểu mẫu: `AB_PRODUCT_00`, Category: `Q0202-06`
2. **Bất thường Thiết bị (AB_MACHINE_MKHC):**
   - URL: `http://192.86.0.226:1122/ABNORMAL/AB_MACHINE_MKHC`
   - Mã biểu mẫu: `AB_P_00`, Category: `Q0202-07`
3. **Bất thường Lỗ khoan (AB_HOLE):**
   - URL: `http://192.86.0.226:1122/ABNORMAL/AB_HOLE`
   - Mã biểu mẫu: `AB_HOLE_00`

---

## 2. Tạo Mới Báo Cáo Bất Thường

- **Vị trí nút:** Nằm tại thanh tiêu đề (thead) của bảng danh sách báo cáo.
- **Biểu tượng:** Nút tròn dấu cộng màu xanh lá (`<i class="fa-solid fa-circle-plus"></i>`, class `w3-button w3-text-green`).
- **Điều kiện phân quyền:** Người dùng phải có quyền `Add = 1` trong nhóm quyền `ab_06` (hoặc `ab_07`). Tài khoản `viewer` chỉ có quyền xem nên nút này không hiển thị hoặc bị khóa.
- **Thao tác:** Bấm nút `+` -> Hệ thống mở tab nhập liệu với mã báo cáo mới tạo tự động theo định dạng `Q0202-06-YYYYMMDD-XXXX`.

---

## 3. Tìm Kiếm & Lọc Báo Cáo

- **Thanh công cụ lọc:** Nằm phía trên bảng dữ liệu, cho phép lọc theo nhiều tiêu chí kết hợp:
  - `Form_Id`: Mã biểu mẫu báo cáo (ví dụ: `Q0202-06-20261027-0007`).
  - `Lot_Id`: Mã lô sản phẩm (ví dụ: `000786-01-000`).
  - `Product_Id`: Mã sản phẩm / mã hàng (ví dụ: `3736-0070`).
  - `Occur_Department`: Công đoạn phát sinh (chọn từ danh mục 64 công đoạn).
  - `Abnormal_Finder`: Người phát hiện bất thường.
  - `Abnormal_Phenomena`: Hiện tượng bất thường / mô tả lỗi.
  - `Progress`: Tiến độ xử lý (`0%` đến `100%`).
  - `Status`: Trạng thái xử lý (1: Đang tiến hành, 3: Đã hoàn tất/đóng).
  - `fromDate` / `toDate`: Khoảng thời gian phát hiện bất thường.
- **Lưu ý kỹ thuật API:**
  - Khi gửi request lọc sang backend `POST /core/dynamics`, trường `Progress` bắt buộc phải có giá trị dạng SQL pattern, ví dụ: `"Progress": " LIKE '%%' "`. Thiếu trường này backend sẽ báo lỗi `sql_cmd has problem`.
  - Người dùng không phải quản trị viên (`isSuperUser = 'N'`) sẽ tự động được gán điều kiện `"Is_Hidden": "N"`.

---

## 4. Sửa Báo Cáo Bất Thường

- **Vị trí nút:** Cột thao tác tại từng dòng bản ghi trong bảng danh sách.
- **Biểu tượng:** Nút cây bút chì màu vàng (`<i class="fa-solid fa-pen-to-square"></i>`, class `w3-button w3-text-yellow`).
- **Điều kiện phân quyền:** Người dùng phải có quyền `Edit = 1` trong nhóm quyền `ab_06`.
- **Thao tác:** Bấm nút cây bút vàng tại dòng tương ứng -> Mở tab chỉnh sửa biểu mẫu với toàn bộ dữ liệu của 7 bước đã lưu trước đó.

---

## 5. Mở Trực Tiếp Báo Cáo Bất Kỳ Qua URL

Hệ thống hỗ trợ tham số truy vấn `formid` trên URL để điều hướng và mở thẳng biểu mẫu mà không cần tìm kiếm thủ công:
- **Cú pháp:**
  ```text
  http://192.86.0.226:1122/ABNORMAL/AB_PRODUCT_MKHC?formid={Form_Id}
  ```
- **Ví dụ thực tế:**
  ```text
  http://192.86.0.226:1122/ABNORMAL/AB_PRODUCT_MKHC?formid=Q0202-06-20261027-0007
  ```
- **Cơ chế hoạt động:** Sự kiện `DOMContentLoaded` trên trình duyệt tự động bóc tách tham số `formid` từ `window.location.search` và kích hoạt hàm `openInputTab(event, formid, '')` để tải và hiển thị chi tiết báo cáo.

---

## 6. Quy Tắc Phân Quyền Ô Nhập (Cell_Id_Grant_List)

Biểu mẫu bất thường áp dụng cơ chế phân quyền chi tiết tới từng ô nhập liệu (Field-level permission):

1. **Kiểm tra quyền người dùng (`onlyView`):**
   - Nếu tài khoản chỉ có quyền `View = 1` mà không có `Add = 1` hoặc `Edit = 1` (như tài khoản `viewer`), biến `onlyView = true`.
   - Toàn bộ danh sách `cellIdGrant` bị xóa rỗng, tất cả các ô nhập (`input`, `textarea`, `select`) đều bị vô hiệu hóa với class `disableTable` và thuộc tính `disabled = true`. Nút lưu `#btn_SaveForm` bị gỡ bỏ khỏi giao diện.
2. **Quy tắc mở khóa ô nhập theo bước và khối:**
   - Mỗi ô nhập có mã định dạng: `StepId_Type_Mode_CellIndex` (ví dụ: `P1_M_M_006`, `P2_O_M_020`).
   - Danh sách phân quyền trả về từ API `Cell_Id_Grant_List` chứa các thông tin: `Step_Id`, `Cell_Index`, `Block_Index`, `Division_In_Charged`, `Allowed_User_Level`.
   - Một ô nhập chỉ được mở cho phép chỉnh sửa khi và chỉ khi thỏa mãn đồng thời:
     - `cell.Step_Id == stepId`
     - `cell.Cell_Index == cellIndex`
     - `cell.Block_Index <= CurrentBlock` (Khối hiện tại đang xử lý).
   - Tất cả các ô không nằm trong danh sách cấp quyền hoặc thuộc các bước chưa tới lượt sẽ bị khóa màu xám để tránh nhập sai thẩm quyền.
