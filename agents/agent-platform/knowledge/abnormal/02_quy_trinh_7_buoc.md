---
id: 02_quy_trinh_7_buoc
title: Quy trình 7 bước xử lý bất thường sản xuất
aliases: [quy trinh 7 buoc, 7 buoc xu ly, b1 b7, luong phe duyet, p1 p7, xu ly hang ng, dieu tra nguyen nhan, doi sach 5 whys, yokoten]
url: /ABNORMAL/AB_PRODUCT_MKHC
chat: read
tools: [lookup_form, get_form_detail]
verified_at: 2026-11-07
---

# Quy Trình 7 Bước Xử Lý Bất Thường Sản Xuất (Q0202-06)

Quy trình quản lý và xử lý bất thường sản phẩm áp dụng tiêu chuẩn kiểm soát chất lượng nghiêm ngặt của nhà máy MKAC, chia làm 7 bước tuần tự từ khi phát hiện tới khi nghiệm thu đóng đối sách.

---

## Bước 1: Nhập Thông Tin Bất Thường (P1 - Bộ Phận Phát Sinh / MA)

### 1.1. Trách nhiệm thực hiện
- Bộ phận phát hiện/phát sinh bất thường (thường là bộ phận Sản xuất - MA, hoặc QA/IQC).

### 1.2. Nội dung khai báo
- **Mã báo cáo (`Report Code`):** Định dạng tự động `Q0202-06-YYYYMMDD-XXXX`.
- **Cấp độ bất thường (`Abnormal Level`):** S, S-1, A, B-1, B-2 (xem định nghĩa chi tiết tại tài liệu cấp độ).
- **Mã sản phẩm / Mã hàng (`Product Part No`):** Ví dụ: `3736-0070`.
- **Mã lô hàng (`Lot No`):** Ví dụ: `000786-01-000`.
- **Lớp lỗi (`NG Layer`):** L1, L2... L8, L9 hoặc toàn bộ các lớp.
- **Công đoạn phát hiện (`Detection Process`):** Chọn từ danh mục 64 công đoạn (ví dụ: AOI, Laser Drilling, Pattern Exposure...).
- **Khu vực / Tầng phát sinh:** 1F, 2F, 3F.
- **Số lượng kiểm tra & lỗi:** Số lượng panel/strip/unit bị ảnh hưởng và tỷ lệ lỗi tương ứng (`%`).
- **Mô tả hiện tượng bất thường (`Abnormal Phenomena`):** Ghi rõ biểu hiện, vị trí, đặc tính lỗi (ví dụ: lệch lỗ khoan, unfill lỗ dài, ngắn mạch, hở mạch, phồng rộp...).

### 1.3. Luồng phê duyệt Bước 1
1. **Bước 1.1:** MA nhập thông tin.
2. **Bước 1.2:** Trưởng ca duyệt.
3. **Bước 1.3:** Chủ nhiệm duyệt.
4. **Bước 1.4:** Trưởng phòng duyệt.
5. **Bước 1.5:** Quản lý nhà máy duyệt (Bắt buộc đối với cấp S).
6. **Bước 1.6:** QA phụ trách duyệt xác nhận thông tin ban đầu.

---

## Bước 2: Nắm Bắt Hiện Trạng & Khoanh Vùng Ảnh Hưởng (P1_4)

### 2.1. Trách nhiệm thực hiện
- Bộ phận MA phối hợp cùng QA và Quản lý sản xuất.

### 2.2. Nội dung thực hiện
- **Kiểm tra lịch sử:** Tra cứu xem lỗi tương tự đã từng xảy ra trên mã hàng hoặc công đoạn này trong quá khứ chưa.
- **Khoanh vùng tính chất lây lan ở 3 khu vực:**
  1. *Khu vực trong công đoạn (WIP):* Khóa và dừng luân chuyển các lô liền kề trước/sau trên cùng chuyền máy.
  2. *Khu vực tồn kho (Warehouse/Stock):* Rà soát tồn kho bán thành phẩm và thành phẩm có cùng điều kiện sản xuất.
  3. *Khu vực đã xuất hàng (Shipped):* Kiểm tra danh sách các lô đã xuất kho tới khách hàng hoặc công đoạn sau.
- **Liệt kê danh sách ảnh hưởng:** Ghi rõ danh sách mã Lot và mã Strip/Panel bị giữ lại để kiểm tra xác suất.

---

## Bước 3: Xử Lý Sản Phẩm (P2 - Bộ Phận Kỹ Thuật PE & Đảm Bảo Chất Lượng QA)

### 3.1. Trách nhiệm thực hiện
- **Bộ phận Kỹ thuật (PE):** Đánh giá kỹ thuật, phân tích nguyên nhân gốc sơ bộ.
- **Bộ phận QA:** Đánh giá độ tin cậy, thực hiện các thử nghiệm vật lý/hóa học/độ bền.

### 3.2. Nội dung phán định xử lý
- **Phán định đối với hàng NG (Lỗi):**
  - *Luân chuyển tái sản xuất (Rework):* Cho phép làm lại theo quy trình hướng dẫn đặc biệt.
  - *Phân loại kiểm tra sửa (Sorting/Repair):* 100% kiểm tra bóc tách sản phẩm đạt và lỗi.
  - *Báo phế (Scrap):* Hủy bỏ hoàn toàn nếu không thể khắc phục hoặc chi phí sửa quá cao.
- **Phán định đối với hàng OK (Đạt yêu cầu sau kiểm tra):**
  - *Có thể luân chuyển xuất hàng (Release to production/shipping).*
  - *Lot out (Tách lô loại trừ).*

### 3.3. Luồng phê duyệt Bước 3
1. **Bước 2.1:** PE nhập kết quả đánh giá kỹ thuật và đề xuất xử lý.
2. **Bước 2.2:** QA phụ trách kiểm tra và duyệt kết quả thử nghiệm độ tin cậy.
3. **Bước 2.3:** Giám đốc bộ phận QA duyệt phê chuẩn phương án xử lý hàng.
4. **Bước 2.4:** Quản lý nhà máy duyệt (Bắt buộc đối với lỗi cấp S).

---

## Bước 4: Điều Tra Nguyên Nhân & Đối Sách (P2_8 - Bộ Phận PE & QA)

### 4.1. Phân tích nguyên nhân gốc rễ (Root Cause Analysis)
- Áp dụng phương pháp 5 Whys (5 Tại sao) và biểu đồ xương cá (4M1E: Man, Machine, Material, Method, Environment).
- Phân biệt rõ:
  - **Nguyên nhân phát sinh:** Tại sao lỗi lại được tạo ra tại công đoạn?
  - **Nguyên nhân lọt lưới:** Tại sao hệ thống kiểm soát trước đó không phát hiện ra lỗi?

### 4.2. Xây dựng đối sách
- **Đối sách tạm thời (Containment Action):** Biện pháp chặn đứng ngay lập tức để không phát sinh thêm sản phẩm lỗi (ví dụ: thay dao, dừng máy, bổ sung trạm kiểm tra thủ công 100%).
- **Đối sách lâu dài (Permanent Corrective Action):** Thay đổi căn bản quy trình, cải tiến đồ gá, cập nhật thông số máy để ngăn chặn lỗi tái diễn vĩnh viễn.
- **Phân công trách nhiệm:** Ghi rõ người phụ trách kiểm tra (`Verifier`), người thực hiện (`PIC`) và ngày cam kết hoàn thành (`Target Date`).

---

## Bước 5: Thông Tin Liên Lạc & Cập Nhật Tiêu Chuẩn (P3 - QA & PE)

### 5.1. Phản hồi thông tin
- Truyền đạt toàn bộ kết quả phân tích và bài học kinh nghiệm về cho công đoạn phát sinh ban đầu (MA) và các ca sản xuất khác.

### 5.2. Cập nhật tài liệu tiêu chuẩn
Bắt buộc phải rà soát và cập nhật hệ thống tài liệu quản lý chất lượng:
- **Tiêu chuẩn khu vực QC:** Bổ sung điểm kiểm tra mới vào bảng hướng dẫn công việc (SOP/WI).
- **Tiêu chuẩn MES:** Cập nhật khóa chặn logic hoặc điều kiện xuất nhập lô trên hệ thống MES.
- **MMSHB:** Cập nhật sổ tay hướng dẫn quản lý thiết bị.
- **FMEA (Phân tích lỗi tiềm ẩn và tác động):** Đánh giá lại mức độ nghiêm trọng (Severity), khả năng xảy ra (Occurrence), khả năng phát hiện (Detection) và tính lại chỉ số RPN.

### 5.3. Luồng phê duyệt Bước 5
1. **Bước 3.1:** QA nhập thông tin cập nhật tiêu chuẩn.
2. **Bước 3.2:** Công đoạn phát sinh xác nhận đã nắm bắt thông tin.
3. **Bước 3.3:** Bộ phận quản lý tiêu chuẩn nhập mã tài liệu đã sửa đổi.
4. **Bước 3.4:** Quản lý nhà máy duyệt.
5. **Bước 3.5:** QA phụ trách xác nhận hoàn tất.

---

## Bước 6: Triển Khai Ngang - Yokoten (P4 - PE & QA)

### 6.1. Mục tiêu
- Phòng ngừa lỗi tương tự xảy ra trên các sản phẩm khác, các dòng máy tương tự hoặc các công đoạn có cơ chế hoạt động giống nhau.

### 6.2. Nội dung đánh giá
- Rà soát toàn bộ danh mục sản phẩm đang chạy: Xác định những mã hàng nào có cấu trúc thiết kế hoặc vật liệu tương tự.
- Kiểm tra các máy cùng model: Đánh giá xem có nguy cơ tiềm ẩn tương tự không.
- Ban hành thông báo phòng ngừa Yokoten và thiết lập thời hạn hoàn thành kiểm tra trên toàn nhà máy.

### 6.3. Luồng phê duyệt Bước 6
1. **Bước 4.1:** PE/QA nhập kế hoạch và phạm vi triển khai ngang.
2. **Bước 4.2:** Giám đốc QA duyệt phạm vi Yokoten.

---

## Bước 7: Nghiệm Thu Hiệu Quả & Đóng Báo Cáo (P4_2 - QA)

### 7.1. Theo dõi và đánh giá sau đối sách
- **Phương pháp theo dõi:** Giám sát liên tục số lượng lô sản xuất sau khi áp dụng đối sách (ví dụ: theo dõi 5 đến 10 lô kế tiếp hoặc trong vòng 30 ngày).
- **Tiêu chuẩn phán định:** Tỷ lệ lỗi duy trì bằng 0% (hoặc dưới ngưỡng PPM cho phép).
- **Kết quả nghiệm thu:** Báo cáo dữ liệu thực tế chứng minh đối sách đã phát huy hiệu quả ổn định.

### 7.2. Phê duyệt đóng báo cáo
- **Bước 4.3:** QA phụ trách kiểm tra bằng chứng nghiệm thu thực tế, tiến hành phê duyệt đóng biểu mẫu.
- **Trạng thái kết thúc:**
  - Tiến độ xử lý đạt **100% (`Progress = 100%`)**.
  - Trạng thái biểu mẫu chuyển sang **Đã đóng (`Status = 3`)**.
