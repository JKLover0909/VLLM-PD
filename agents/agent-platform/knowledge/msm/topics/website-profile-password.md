---
id: website-profile-password
title: Thông tin cá nhân và đổi mật khẩu đăng nhập tài khoản MSM
aliases: [đổi mật khẩu, doi mat khau, đổi mật khẩu ở đâu, quy định mật khẩu, thông tin cá nhân, xem hồ sơ, xem profile]
url:
chat: none
tools: []
sources: [pages/home-page/home-profile.js:83-197, pages/home-page/home-page.js:51-56, main-layout.js:151, components/common/m-appbar/m-appbar.js:69-108]
verified_at: 2026-11-11
---

## Xem thông tin cá nhân

Thông tin cá nhân được hiển thị trực tiếp tại Trang chủ `/app/home-page/`. Menu ảnh đại diện trên thanh trên cùng không có liên kết đến trang hồ sơ cá nhân. Màn hình hồ sơ hiển thị họ tên, thư điện tử, số điện thoại, tên đăng nhập, mã nhân viên, mã nhóm, mã bộ phận và tên bộ phận. Chức năng chỉnh sửa thông tin cá nhân hiện chưa hỗ trợ trên giao diện.

## Các bước đổi mật khẩu đăng nhập

Người dùng đã đăng nhập vào website MSM tự đổi mật khẩu tài khoản của mình trên màn hình Trang chủ:

1. Truy cập Trang chủ từ thanh điều hướng bên trái.
2. Nhấn nút Change Password ngay dưới họ tên và thư điện tử ở đầu trang để mở hộp thoại.
3. Nhập mật khẩu mới và nhập lại xác nhận mật khẩu.
4. Nhấn nút Confirm để lưu lại (nhấn Cancel để hủy). Hệ thống không hỏi mật khẩu cũ. Hệ thống hiện thông báo đã đổi xong khi hoàn tất.

Hệ thống kiểm tra tính hợp lệ của mật khẩu mới trước khi gửi yêu cầu đổi:

- Độ dài phải đạt từ 8 ký tự trở lên.
- Phải có ít nhất một chữ cái in hoa.
- Phải có ít nhất một chữ cái thường.
- Phải có ít nhất một chữ số.
- Phải có ít nhất một ký tự đặc biệt thuộc nhóm !@#$%^&*()_+-=[]{};':"\|,.<>/? (ví dụ ! @ # $; dấu nháy ngược và dấu ~ không được tính).
- Giá trị xác nhận phải trùng khớp hoàn toàn với mật khẩu mới.
