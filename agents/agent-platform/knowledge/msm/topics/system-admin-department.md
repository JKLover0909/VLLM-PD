---
id: system-admin-department
title: Quản lý người dùng: bộ phận
aliases: [quản lý người dùng bộ phận, bộ phận, phòng ban, danh mục bộ phận, department, thêm bộ phận, xóa bộ phận, đổi tên bộ phận, quản lý department]
url: /app/system-management/
chat: read
tools: [list_departments]
sources: [04_HUONG_DAN_SU_DUNG_HDSD.md §2.9, main-layout.js:184-196]
verified_at: 2026-11-05
---

## Màn hình

Cùng menu Quản lý người dùng tại `/app/system-management/`, chỉ hiện với tài khoản có quyền; chi tiết màn hình theo tài liệu gốc, chưa xác minh trên mã nguồn. Cho phép thêm, sửa, xóa các bộ phận hoặc phòng ban quản lý thiết bị.

## Quy tắc xóa

Hệ thống chặn không cho xóa một bộ phận khi còn bất kỳ thiết bị MSM hoặc MSA nào (kể cả thiết bị trong mục lưu trữ) đang gắn với bộ phận đó. Muốn xóa, phải chuyển các thiết bị sang bộ phận khác trước.
