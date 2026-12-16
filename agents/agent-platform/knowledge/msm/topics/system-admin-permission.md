---
id: system-admin-permission
title: Quản lý người dùng: phân quyền
aliases: [quản lý người dùng, phân quyền người dùng, cấp quyền, has permission, quyền thao tác, tài khoản chỉ xem, quyền admin, system management, quản trị người dùng, quyền hiệu chuẩn phán định]
url: /app/system-management/
chat: read
tools: [check_permission]
sources: [04_HUONG_DAN_SU_DUNG_HDSD.md §2.9, 03_PHAN_QUYEN_USER_VA_CHUC_NANG.md §1, main-layout.js:184-196]
verified_at: 2026-11-05
---

## Màn hình

Menu Quản lý người dùng tại `/app/system-management/`, chỉ hiện với tài khoản có quyền. Mục phân quyền cấp hoặc thu hồi quyền thao tác bằng cách bật Y hoặc tắt N cho một mã nhân viên; hệ thống kiểm tra mã nhân viên tồn tại trước khi lưu.

## Chỉ xem và toàn quyền

Tài khoản được bật Y (`HAS_PERMISSION` = Y) làm được mọi thao tác: thêm, sửa, xóa, lưu trữ máy, nhập hiệu chuẩn, phán định và quản trị hệ thống. Tài khoản tắt N hoặc chưa có trong danh sách (`HAS_PERMISSION` = N) chỉ xem được các màn hình MSM và MSA, lọc dữ liệu, xem lịch sử, tải file đính kèm và xuất Excel; menu Quản lý người dùng chỉ hiện với tài khoản có quyền nên nhóm này không thấy menu này. Mọi nút thay đổi dữ liệu bị chặn. Không có sự tách quyền riêng giữa người nhập hiệu chuẩn và người phán định: hai việc này cùng một nhóm quyền.

## Giới hạn tài liệu

Chi tiết màn hình theo tài liệu gốc, chưa xác minh trên mã nguồn.
