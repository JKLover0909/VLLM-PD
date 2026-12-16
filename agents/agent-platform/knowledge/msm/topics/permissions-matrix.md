---
id: permissions-matrix
title: Ma trận phân quyền theo màn hình
aliases: [ma trận phân quyền, quyền theo màn hình, màn hình nào cần quyền, ai được sửa máy, chỉ xem được gì, quyền xuất excel, viewer, quyền và chức năng, phân quyền chức năng]
url:
chat: read
tools: [check_permission]
sources: [03_PHAN_QUYEN_USER_VA_CHUC_NANG.md §2, 03_PHAN_QUYEN_USER_VA_CHUC_NANG.md §4]
verified_at: 2026-11-05
---

## Hai nhóm quyền

Hệ thống chỉ có hai nhóm tài khoản: nhóm toàn quyền và nhóm chỉ xem. Toàn quyền thực hiện mọi thao tác trên mọi màn hình; không có sự tách quyền riêng giữa người nhập hiệu chuẩn và người phán định.

## Chỉ xem được gì

Nhóm chỉ xem xem được các màn hình MSM và MSA: danh sách và chi tiết thiết bị, lịch sử hiệu chuẩn, kế hoạch, sơ đồ dẫn chuẩn, tải file đính kèm (chứng chỉ, record sheet, báo cáo) và xuất Excel trên các màn hình danh sách và kế hoạch. Menu Quản lý người dùng tại `/app/system-management/` chỉ hiện với tài khoản có quyền, nên nhóm chỉ xem không thấy menu này.

## Cần quyền để làm gì

Mọi nút thay đổi dữ liệu cần quyền toàn quyền: thêm, sửa, đổi trạng thái, lưu trữ, khôi phục, xóa thiết bị MSM và MSA; nhập hiệu chuẩn; phán định MSM và phán định từng kỳ MSA; tải hoặc xóa file kế hoạch tháng; thêm, sửa, xóa đơn vị và file sơ đồ dẫn chuẩn; cấu hình email nhận cảnh báo, cấp quyền và quản lý bộ phận; chuyển dữ liệu MSA sang năm mới. Bấm nút không có quyền sẽ nhận thông báo tài khoản không có quyền thực hiện chức năng này.

## Người phụ trách

Được gắn làm người phụ trách (MSM) hoặc người quản lý (MSA) trên một máy không tự động cấp quyền cho tài khoản đó; việc gắn tên chỉ thể hiện trách nhiệm bảo quản máy và để nhận email nhắc lịch.
