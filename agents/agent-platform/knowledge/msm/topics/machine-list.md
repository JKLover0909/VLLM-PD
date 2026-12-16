---
id: machine-list
title: Danh sách thiết bị đo
aliases: [danh sách thiết bị đo, danh sách máy, danh mục thiết bị, trang thiết bị đo, trạng thái quá hạn, sắp đến hạn hiệu chuẩn, expiring soon, overdue, thêm thiết bị mới, thêm máy đo, đổi trạng thái máy, xuất excel danh sách, export excel, xuất file]
url: /app/msm-machine/msm-machine-list
chat: write
tools: [search_machines, prepare_form, propose_create_machine, propose_change_status, propose_activate, propose_archive]
sources: [04_HUONG_DAN_SU_DUNG_HDSD.md §2.2, 04_HUONG_DAN_SU_DUNG_HDSD.md §3 Câu 4, msm-machine-detail.js:73, 183-203]
verified_at: 2026-11-05
---

## Trạng thái hiển thị

Cột trạng thái hiệu chuẩn tự tính trên giao diện so với ngày hiện tại và hạn hiệu chuẩn kế tiếp: Quá hạn (màu đỏ) khi ngày hiện tại đã vượt quá hạn hiệu chuẩn kế tiếp hoặc hạn này đang trống; Sắp đến hạn (màu cam) khi thời gian còn lại đến hạn không quá 45 ngày; Còn hạn khi còn trên 45 ngày; Đang hiệu chuẩn khi đã nhập hiệu chuẩn hoặc lưu nháp phán định và đang chờ phán định đạt; Không cần hiệu chuẩn (màu xám) khi máy không được đánh dấu cần hiệu chuẩn hoặc đang ở trạng thái chưa sử dụng, hỏng, thanh lý. Cờ chưa hiệu chuẩn lần đầu không được dùng để quyết định trạng thái hiển thị; việc tính toán chỉ dựa trên hạn hiệu chuẩn kế tiếp.

## Thao tác trên danh sách

Tìm kiếm và lọc theo mã máy, tên máy, bộ phận, model, serial, trạng thái, trạng thái hiệu chuẩn và có đánh giá MSA. Thêm thiết bị mới: nhập mã thiết bị (bắt buộc duy nhất trên toàn hệ thống), tên, model, serial, bộ phận và người phụ trách; khi nhập xong model, hệ thống gợi ý thông số từ máy gần nhất cùng model. Đổi trạng thái máy, lưu trữ máy và xuất Excel ngay trên danh sách.

## Tích chọn MSA khi lưu

Khi lưu máy MSM (thêm mới hoặc sửa) nếu tích chọn MSA: hệ thống chỉ tạo thiết bị tương ứng bên phân hệ MSA; không tự tạo dòng kế hoạch hay phán định MSA nào. Khi bỏ tích chọn và lưu: hệ thống xóa thiết bị MSA liên kết cùng phán định MSA của năm hiện tại.
