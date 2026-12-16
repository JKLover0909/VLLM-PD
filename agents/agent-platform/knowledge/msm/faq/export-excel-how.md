---
id: export-excel-how
topic: website-table-tools
title: Cách xuất danh sách thiết bị ra tệp Excel như thế nào?
aliases: [tải excel bảng, tải file excel danh sách, cách xuất excel, tải file excel]
url:
chat: none
tools: []
sources: [components/common/m-advance-table/m-advance-table-toolbar.js:65-70, components/common/m-advance-table/m-advance-table-state.js:898-923, components/common/m-calendar-customize/m-calendar-customize.js:262-263]
verified_at: 2026-11-11
---

Trên màn hình có bảng dữ liệu (ví dụ Machine List), bấm nút Export excel for current page ở thanh công cụ phía trên bảng để tải tệp Excel về máy. Nút chỉ xuất các dòng đang hiển thị ở trang phân trang hiện tại, không phải toàn bộ danh sách (muốn lấy trang khác thì chuyển trang rồi bấm lại), và không phải màn hình nào cũng có nút này; tệp có tên với tên tệp `<tên bảng>_<ngày>.xlsx`. Đối với lịch kế hoạch hiệu chuẩn (Plan), người dùng dùng nút Export file riêng của lịch.
