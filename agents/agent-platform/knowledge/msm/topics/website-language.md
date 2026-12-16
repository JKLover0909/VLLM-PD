---
id: website-language
title: Chuyển đổi ngôn ngữ giao diện
aliases: [đổi ngôn ngữ, đổi ngôn ngữ sang tiếng Anh, doi ngon ngu, thay đổi ngôn ngữ, switch language, chọn ngôn ngữ]
url:
chat: none
tools: []
sources: [components/common/m-appbar/m-lang.js:65-118, components/common/m-appbar/m-appbar.js:218, app-lang.js:58-61, app-lang.js:130, pages/login/login.js:72]
verified_at: 2026-11-11
---

## Chuyển ngôn ngữ trên giao diện chính và trang đăng nhập

Hệ thống hỗ trợ bốn ngôn ngữ hiển thị gồm Tiếng Việt (vi), English (en), Tiếng Trung giản thể (zh-Hans) và Tiếng Nhật (ja). Người dùng nhấn vào biểu tượng quả địa cầu nằm ở thanh trên cùng bên phải để mở danh sách chọn ngôn ngữ. Ngoài ra, trên màn hình đăng nhập `/login` cũng có sẵn biểu tượng quả địa cầu ở góc trên bên phải để chuyển đổi trước khi đăng nhập.

## Lưu trữ và tải lại trang

Khi chọn một ngôn ngữ khác với ngôn ngữ hiện tại, hệ thống sẽ lưu lựa chọn vào cookie trên trình duyệt với thời hạn một năm và tự động tải lại trang để áp dụng toàn bộ nhãn hiển thị theo ngôn ngữ mới.
