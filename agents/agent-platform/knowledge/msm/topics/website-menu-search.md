---
id: website-menu-search
title: Tìm kiếm menu trên thanh trên cùng
aliases: [tìm kiếm menu, tim kiem menu, tìm màn hình, tra cứu menu, menu search]
url:
chat: none
tools: []
sources: [components/common/m-appbar/m-menu-search.js:62-114, components/common/m-appbar/m-appbar.js:218, main-layout.js:146-196]
verified_at: 2026-11-11
---

## Chức năng ô tìm kiếm menu

Ô tìm kiếm trên thanh trên cùng hỗ trợ tra cứu nhanh các mục thuộc menu điều hướng chính bên trái. Gõ từ khóa vào ô rồi chọn một dòng kết quả (tối đa 10 dòng). Kết quả khớp theo cả tên gốc tiếng Anh và tên theo ngôn ngữ đang dùng. Khi người dùng nhấp vào một dòng kết quả, hệ thống điều hướng thẳng đến đường dẫn của menu tương ứng.

## Phạm vi tìm kiếm và giới hạn

Ô tìm kiếm chỉ quét các mục menu chính được cấu hình ở thanh bên trái (gồm Trang chủ, Quản lý thiết bị đo và Quản lý người dùng nếu tài khoản có quyền). Tính năng này không tìm được các tab con bên trong như Plan (kế hoạch hiệu chuẩn), Machine List (danh sách thiết bị) hay Machine Archive (thiết bị lưu trữ); người dùng cần vào mục Quản lý thiết bị đo rồi bấm trực tiếp vào từng tab cần xem.
