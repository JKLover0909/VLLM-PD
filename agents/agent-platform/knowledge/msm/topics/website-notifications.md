---
id: website-notifications
title: Thông báo nội bộ trên thanh trên cùng
aliases: [thông báo trên chuông, đánh dấu đã đọc, thông báo chuông, thong bao chuong, xem thông báo, xem thong bao]
url:
chat: none
tools: []
sources: [components/common/m-notification/m-notification-header.js:46, components/common/m-notification/m-notification.js:187-222, components/common/m-notification/m-notification.js:354-409, components/common/m-notification/m-notification.js:544-577, components/common/m-notification/m-notification-item.js:110-123, components/common/m-notification/m-notification-list.js:52-57]
verified_at: 2026-11-11
---

## Biểu tượng chuông thông báo và danh sách

Biểu tượng hình chuông trên thanh trên cùng hiển thị số lượng thông báo chưa đọc. Khi nhấp vào chuông, bảng danh sách mở ra gồm hai tab: Chưa đọc (Unread) và Tất cả (All). Các thông báo được tự động gom nhóm theo ngày (Today, Yesterday hoặc ngày tháng cụ thể). Mỗi mục thông báo thể hiện mức độ ưu tiên theo nhãn (Low, Medium, High, Urgent).

## Tương tác và nhận thông báo mới

Khi có thông báo mới gửi tới, một thông báo nổi báo số tin mới hiện lên và tiêu đề trang nhấp nháy. Người dùng có thể đánh dấu đã đọc từng thông báo bằng cách nhấn vào mục thông báo đó, hoặc nhấn nút Đánh dấu tất cả đã đọc (nhãn gốc Mark all as read) trên phần đầu của bảng thông báo để cập nhật toàn bộ. Đây là thông báo trong giao diện web, không liên quan đến thư điện tử cảnh báo.
