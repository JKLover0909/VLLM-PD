---
id: dashboard
title: Thẻ tổng quan trên Danh sách thiết bị
aliases: [thẻ tổng quan, dashboard, bảng tổng quan, tổng quan thiết bị, thẻ trạng thái, thống kê nhanh, tình hình thiết bị, dashboard ở đâu, xem tổng quan, dashboard msm]
url: /app/msm-machine/msm-machine-list
chat: read
tools: [get_overview]
sources: [04_HUONG_DAN_SU_DUNG_HDSD.md §2.1, msm-machine-list.js:741, 1096-1106, pages/msm-machine/msm-machine.js:45-320]
verified_at: 2026-11-05
---

## Vị trí

Thẻ tổng quan không phải một trang riêng: các thẻ nằm ngay trên đầu trang Danh sách thiết bị đo `/app/msm-machine/msm-machine-list`. Người dùng mở trang này là thấy ngay các thẻ thống kê mà không cần vào màn hình khác.

## Ý nghĩa các thẻ

Sáu thẻ trên trang: Tổng số thiết bị (Total equipment) — tổng số máy đang quản lý, không tính máy đã lưu trữ; Còn hạn (Start calibration) — hạn hiệu chuẩn kế tiếp còn trên 45 ngày; Sắp đến hạn (Expiring soon) — còn không quá 45 ngày đến hạn; Đang hiệu chuẩn (In progress) — đã nhập hiệu chuẩn hoặc lưu nháp phán định, đang chờ phán định đạt; Quá hạn (Overdue) — ngày hiện tại đã vượt quá hạn hiệu chuẩn kế tiếp hoặc hạn này đang trống; Không cần hiệu chuẩn (No need calibration) — máy không yêu cầu hiệu chuẩn định kỳ. Bấm vào một thẻ để lọc danh sách thiết bị theo trạng thái đó.

## Tra qua chat

Khi người dùng hỏi tình hình tổng quan, agent dùng công cụ `get_overview` để lấy số liệu mới nhất thay vì tự nêu một con số; các thẻ trên trang chỉ phản ánh đúng tại thời điểm người dùng mở trang.
