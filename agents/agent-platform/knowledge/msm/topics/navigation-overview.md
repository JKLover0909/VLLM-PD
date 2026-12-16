---
id: navigation-overview
title: Tổng quan menu và điều hướng
aliases: [tổng quan menu, menu điều hướng, menu chính, thanh menu, các màn hình của hệ thống, tìm màn hình, chức năng ở đâu, vào màn hình nào, sơ đồ menu, hướng dẫn di chuyển]
url:
chat: none
tools: []
sources: [04_HUONG_DAN_SU_DUNG_HDSD.md §1, pages/msm-machine/msm-machine.js:45-320, main-layout.js:160-196, components/common/m-appbar/m-appbar.js:69-108, components/common/m-appbar/m-appbar.js:218, components/common/m-breadcrump.js:39-46, components/common/m-menu-bar/m-menu-bar.js:52, components/common/m-menu-bar/m-menu-bar.js:143-144, components/common/m-menu-bar/m-menu-bar.js:246]
verified_at: 2026-11-11
---

## Thanh trên cùng và thanh bên

Thanh trên cùng (appbar) chứa đường dẫn phân cấp (breadcrumb), ô tìm kiếm menu nhanh, biểu tượng quả địa cầu để chuyển đổi ngôn ngữ, biểu tượng chuông thông báo nội bộ và menu ảnh đại diện chứa mục Logout để đăng xuất. Dòng đường dẫn phân cấp hiển thị vị trí màn hình hiện tại bằng nhãn chữ thuần và không hỗ trợ nhấp chuột để điều hướng. Thanh menu bên trái được trang bị nút mũi tên chevron để thu nhỏ hoặc mở rộng thanh điều hướng khi làm việc.

Tên các nút và tab trong tài liệu này ghi theo nhãn gốc tiếng Anh trên website (ví dụ Change Password, Logout); nếu không thấy đúng nhãn đó, hãy tìm nút có ý nghĩa tương ứng.

## Menu chính

Menu bên trái có Trang chủ và mục Quản lý thiết bị đo tại `/app/msm-machine/`; toàn bộ màn hình MSM và MSA nằm trong các tab của mục này (Plan là kế hoạch hiệu chuẩn, Machine List là danh sách thiết bị, Calib Trace Diagram là sơ đồ dẫn chuẩn, Machine Archive là thiết bị lưu trữ, rồi MSA Plan, MSA Machine List, MSA Machine Archive). Menu Quản lý người dùng tại `/app/system-management/` chỉ hiện với tài khoản có quyền.

## Các màn hình MSM

Danh sách thiết bị đo tại `/app/msm-machine/msm-machine-list`, thẻ tổng quan nằm ngay đầu trang này. Chi tiết một thiết bị mở từ danh sách (người có quyền nhấp chuột phải vào dòng rồi chọn Edit general info), tại `/app/msm-machine/msm-machine-list/msm-machine-detail`; các bước hiệu chuẩn và phán định nằm ở `/app/msm-machine/msm-machine-list/msm-machine-calibration` và lịch sử tại `/app/msm-machine/msm-machine-list/msm-machine-history`. Kế hoạch hiệu chuẩn là trang mặc định `/app/msm-machine/` ở tab Plan. Sơ đồ dẫn chuẩn tại `/app/msm-machine/msm-calib-trace-diagram`. Thiết bị lưu trữ tại `/app/msm-machine/msm-machine-archive`.

## Các màn hình MSA

Danh sách thiết bị MSA tại `/app/msm-machine/msa-machine-list`, chi tiết tại `/app/msm-machine/msa-machine-list/msa-machine-detail`, lưu trữ tại `/app/msm-machine/msa-machine-archive`. Kế hoạch và phán định MSA tại `/app/msm-machine/msa-plan`, chi tiết một thiết bị tại `/app/msm-machine/msa-plan/msa-plan-detail`. Đây đều là các tab trong mục Quản lý thiết bị đo.
