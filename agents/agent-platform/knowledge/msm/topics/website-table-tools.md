---
id: website-table-tools
title: Công cụ bảng dữ liệu và thao tác hàng loạt
aliases: [xuất excel danh sách thiết bị, xuất excel, xuat excel danh sach may, công cụ bảng, tìm kiếm trên bảng, lọc bảng, sắp xếp cột]
url:
chat: none
tools: []
sources: [pages/msm-machine/msm-machine-list.js:353-431, components/common/m-advance-table/m-advance-table-toolbar.js:51-105, components/common/m-advance-table/m-advance-table-state.js:898-923, components/common/m-advance-table/toolbar/m-advance-table-customize.js:50-155, components/common/m-advance-table/toolbar/m-advance-table-bulk-actions.js:50-70, pages/msm-machine/msm-machine-list.js:534-546, components/common/m-advance-table/context-menu-controller.js:77-123, pages/msm-machine/msm-machine.js:384-387, components/common/m-advance-table/m-advance-table-row.js:76-91]
verified_at: 2026-11-11
---

## Thanh công cụ bảng dữ liệu

Bảng dữ liệu nâng cao trên các màn hình cung cấp các công cụ sau trên thanh công cụ (mỗi màn hình bật hoặc tắt từng công cụ riêng, ví dụ Sơ đồ dẫn chuẩn không có tùy biến cột):

- Ô tìm kiếm nhanh: lọc cục bộ dữ liệu trên trang hiện tại theo từ khóa (Search in current page).
- Tùy biến cột hiển thị (Customize): cho phép chọn ẩn hiện từng cột dữ liệu và kéo thả sắp xếp lại thứ tự cột, có nút đặt lại về mặc định.
- Nút đặt lại toàn bộ cấu hình: biểu tượng làm mới (Refresh all configuration) cạnh tên bảng giúp xóa sạch các bộ lọc và đưa bảng về trạng thái ban đầu.
- Xuất dữ liệu Excel: nút xuất Excel trên thanh công cụ chỉ xuất các dòng thuộc trang hiện tại thành tệp có tên theo mẫu `<tên bảng>_<ngày>.xlsx`.

## Thao tác hàng loạt và mở chi tiết

Trên bảng Danh sách thiết bị đo, người dùng tích chọn một hoặc nhiều dòng để kích hoạt thanh công cụ thao tác hàng loạt (bulk actions). Các hành động hàng loạt gồm: các nút Scrap, Broken, Unused và Archive trên thanh thao tác.

Chọn nhiều dòng và thao tác hàng loạt chỉ có với tài khoản có quyền chỉnh sửa; tài khoản chỉ xem không tích chọn dòng được. Để mở màn hình chi tiết thiết bị, người có quyền nhấp chuột phải vào dòng rồi chọn Edit general info trong menu ngữ cảnh (context menu); nhấp chuột trái chỉ dùng để chọn dòng. Menu ngữ cảnh của người có quyền còn có các mục Start calibrate/Continue Calibrate, Calibration judgement, View lastest calibration result, View history, Edit calibration file, Mark as active, Mark as scrap, Mark as broken, Mark as unused và Archive. Tài khoản chỉ xem chỉ có View lastest calibration result và View history.
