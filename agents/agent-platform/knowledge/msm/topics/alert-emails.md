---
id: alert-emails
title: Email cảnh báo hiệu chuẩn
aliases: [email cảnh báo, email nhắc lịch hiệu chuẩn, quản lý email, send email, người nhận email, danh sách email, thông báo hiệu chuẩn, email msa, cờ send email, thời điểm gửi email]
url: /app/system-management/
chat: read
tools: [get_alert_recipients]
sources: [04_HUONG_DAN_SU_DUNG_HDSD.md §2.9, 04_HUONG_DAN_SU_DUNG_HDSD.md §3 Câu 5, main-layout.js:184-196]
verified_at: 2026-11-05
---

## Màn hình

Cùng menu Quản lý người dùng tại `/app/system-management/`, chỉ hiện với tài khoản có quyền; chi tiết màn hình theo tài liệu gốc, chưa xác minh trên mã nguồn. Cho phép thêm, sửa, xóa địa chỉ email nhận cảnh báo; mỗi địa chỉ có cờ `SEND_EMAIL` bật hoặc tắt nhận thư.

## Người nhận

Người nhận gồm các địa chỉ trong danh sách đang bật cờ nhận thư, cộng với người phụ trách của từng máy MSM hoặc người quản lý của từng máy MSA.

## Thời điểm gửi

Theo tài liệu gốc: hệ thống kiểm tra lúc 08:00 và gửi định kỳ vào các ngày 1, 11, 21 và ngày cuối cùng của mỗi tháng; thời điểm gửi theo tài liệu gốc, chưa xác minh.
