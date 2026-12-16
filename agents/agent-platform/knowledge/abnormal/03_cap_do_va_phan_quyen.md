---
id: 03_cap_do_va_phan_quyen
title: Cấp độ bất thường và phân cấp thẩm quyền phê duyệt
aliases: [cap do bat thuong, phan cap phe duyet, cap s, cap s-1, cap a, cap b-1, cap b-2, truong ca, chu nhiem, truong phong, quan ly nha may, giam doc qa]
url: /ABNORMAL/AB_PRODUCT_MKHC
chat: read
tools: [lookup_form, get_form_detail]
verified_at: 2026-11-07
---

# Định Nghĩa Cấp Độ Bất Thường & Phân Cấp Thẩm Quyền Phê Duyệt

Tài liệu này quy định tiêu chuẩn phân loại cấp độ nghiêm trọng của sự cố chất lượng và ma trận thẩm quyền phê duyệt tương ứng trên hệ thống Quản lý Bất thường MKAC.

---

## 1. Bảng Định Nghĩa Các Cấp Độ Bất Thường

| Cấp Độ | Mức Độ Nghiêm Trọng | Tiêu Chí Phân Loại & Tác Động | Thẩm Quyền Phê Duyệt Cao Nhất |
|---|---|---|---|
| **S** | Đặc biệt nghiêm trọng (Critical) | • Nguy cơ liên quan đến an toàn lao động, cháy nổ, pháp lý.<br>• Khiếu nại nghiêm trọng từ khách hàng (Customer Claim).<br>• Lỗi lọt lưới đã xuất sang khách hàng có nguy cơ bị triệu hồi (Recall).<br>• Dừng toàn bộ dây chuyền nhà máy hoặc thiệt hại tài chính rất lớn (> 500 triệu VNĐ). | **Quản lý nhà máy (Plant Manager)** duyệt bắt buộc tại B1, B3, B5. |
| **S-1** | Nghiêm trọng cấp 1 (Major High) | • Nguy cơ cao ảnh hưởng đến lịch giao hàng cho khách hàng trọng điểm.<br>• Tỷ lệ lỗi vượt ngưỡng giới hạn đỏ (> 30% lô hàng hoặc > 50 panel).<br>• Sự cố thiết bị dừng sản xuất trên 8 giờ liên tục. | **Giám đốc QA & Trưởng phòng** phê duyệt. |
| **A** | Nghiêm trọng nội bộ (Major) | • Lỗi chất lượng nghiêm trọng phát hiện trong nội bộ nhà máy trước khi xuất xưởng.<br>• Lỗi lây lan qua nhiều công đoạn hoặc nhiều lô sản phẩm.<br>• Tỷ lệ phế phẩm cao (10% - 30%).<br>• Cần có hành động sửa chữa quy mô lớn. | **Trưởng phòng phụ trách & Giám đốc QA**. |
| **B-1** | Trung bình (Moderate) | • Bất thường phát hiện cục bộ tại một công đoạn cụ thể.<br>• Tỷ lệ lỗi vượt mức tiêu chuẩn thông thường (5% - 10%).<br>• Có thể phân loại, bóc tách và sửa chữa được ngay tại xưởng. | **Chủ nhiệm (Supervisor) & QA phụ trách**. |
| **B-2** | Nhẹ (Minor) | • Sai lệch nhỏ, phát sinh đơn lẻ trên số lượng ít sản phẩm (< 5%).<br>• Khắc phục nhanh chóng bằng điều chỉnh thông số hoặc thao tác vận hành.<br>• Không ảnh hưởng đến các công đoạn kế tiếp. | **Trưởng ca (Shift Leader) & QA phụ trách**. |

---

## 2. Ma Trận Thẩm Quyền Phê Duyệt Theo Bước

Quy trình 7 bước được phân rã thành các bước duyệt con tương ứng trong hệ thống (`STEP_NAME_MAP`):

### Giai đoạn Bước 1: Tiếp nhận & Xác nhận bất thường
- **P1|1:** Người phát hiện / Nhân viên MA lập báo cáo.
- **P1|2 (Trưởng ca):** Xác nhận hiện trường thực tế, số lượng hàng lỗi ban đầu.
- **P1|3 (Chủ nhiệm):** Kiểm tra tính đầy đủ của thông tin và phương án khoanh vùng tạm thời.
- **P1|4 (Trưởng phòng MA):** Duyệt mức độ nghiêm trọng và yêu cầu xử lý liên phòng ban.
- **P1|5 (Quản lý nhà máy):** **Bắt buộc phê duyệt nếu là sự cố cấp S**. Đối với cấp S-1/A/B, hệ thống có thể tự động bỏ qua bước này theo cấu hình.
- **P1|6 (QA phụ trách):** QA nghiệm thu bước khai báo ban đầu để chuyển giao cho kỹ thuật xử lý.

### Giai đoạn Bước 3: Phán định & Xử lý sản phẩm (P2)
- **P2|1:** Kỹ sư PE nhập kết quả phân tích kỹ thuật và phương án xử lý lô hàng (Rework, Scrap, Release).
- **P2|2 (QA phụ trách):** Duyệt kết quả thử nghiệm độ tin cậy và báo cáo kiểm tra.
- **P2|3 (Giám đốc QA):** Phê chuẩn phương án xử lý lô hàng cuối cùng.
- **P2|4 (Quản lý nhà máy):** Phê chuẩn bắt buộc đối với các phương án hủy lô hoặc xuất ngoại lệ của cấp S.

### Giai đoạn Bước 5: Cập nhật tiêu chuẩn & Đào tạo (P3)
- **P3|1:** QA lập kế hoạch sửa đổi tài liệu/tiêu chuẩn.
- **P3|2 (CĐ phát sinh):** Đại diện công đoạn ký cam kết tuân thủ tiêu chuẩn mới.
- **P3|3 (Bộ phận Quản lý Tiêu chuẩn):** Xác nhận đã ban hành tài liệu sửa đổi (SOP, FMEA, MMSHB).
- **P3|4 (Quản lý nhà máy):** Phê duyệt cấp nhà máy đối với tiêu chuẩn cấp S.
- **P3|5 (QA phụ trách):** Nghiệm thu cập nhật tiêu chuẩn hoàn tất.

### Giai đoạn Bước 6 & 7: Triển khai ngang & Đóng đối sách (P4)
- **P4|1:** PE/QA đề xuất danh sách các dòng sản phẩm/thiết bị cần Yokoten.
- **P4|2 (Giám đốc QA):** Phê chuẩn phạm vi và thời hạn hoàn thành Yokoten.
- **P4|3 (QA phụ trách):** Nghiệm thu kết quả theo dõi sau đối sách và đóng báo cáo (`Progress = 100%`).
