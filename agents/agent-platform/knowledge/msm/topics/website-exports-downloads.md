---
id: website-exports-downloads
title: Xuất tệp kế hoạch và tải tệp đính kèm
aliases: [xuất tệp kế hoạch, export file kế hoạch, tải tệp đính kèm, đính kèm tháng kế hoạch, tải sơ đồ dẫn chuẩn]
url:
chat: none
tools: []
sources: [components/common/m-calendar-customize/m-calendar-customize.js:234-236, components/common/m-calendar-customize/m-calendar-customize.js:262-263, components/common/m-calendar-customize/m-calendar-customize.js:412-596, components/common/m-calendar-customize/m-calendar-customize.js:672-804, pages/msm-machine/msm-calib-trace-diagram.js:581-632]
verified_at: 2026-11-11
---

## Xuất tệp Excel từ lịch kế hoạch và quản lý tệp tháng

Trên giao diện lịch kế hoạch hiệu chuẩn (Plan), người dùng sử dụng nút Export file để xuất danh sách kế hoạch đang hiển thị theo bộ lọc và chế độ xem hiện tại (năm hoặc tháng) ra tệp Excel. Tên tệp xuất ra có dạng `<tên lịch>_<năm_tháng_ngày>.xlsx`. Ngoài ra, giao diện lịch cho phép tải lên tệp đính kèm theo từng tháng kế hoạch (khi có quyền chỉnh sửa) hoặc mở cửa sổ xem lại các tệp đính kèm của tháng đó.

## Tải tệp đính kèm trên sơ đồ dẫn chuẩn

Tại màn hình Sơ đồ dẫn chuẩn (Calib Trace Diagram), người dùng có thể tải trực tiếp các tệp đính kèm của thiết bị về máy bằng cách nhấp vào tên tệp đính kèm (chữ gạch chân) trong bảng; không có nút tải xuống riêng. Tệp được tải về theo tên gốc; nếu tải lỗi thì giao diện không hiện thông báo gì.
