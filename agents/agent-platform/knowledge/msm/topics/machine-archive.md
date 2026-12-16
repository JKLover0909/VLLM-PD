---
id: machine-archive
title: Thiết bị đo lưu trữ
aliases: [thiết bị lưu trữ, máy đã lưu trữ, kho lưu trữ thiết bị, khôi phục thiết bị, restore thiết bị, xóa vĩnh viễn thiết bị, archive, lưu trữ máy đo]
url: /app/msm-machine/msm-machine-archive
chat: write
tools: [propose_archive]
sources: [04_HUONG_DAN_SU_DUNG_HDSD.md §2.4, msm-machine-archive.js]
verified_at: 2026-11-05
---

## Danh sách lưu trữ

Hiển thị các thiết bị đo đã đưa vào kho lưu trữ, tại `/app/msm-machine/msm-machine-archive`.

## Khôi phục và lưu trữ

Khôi phục đưa máy trở lại danh sách theo dõi chính; lưu trữ đưa máy vào kho. Hai thao tác này chỉ đổi trạng thái lưu trữ của thiết bị MSM; thiết bị MSA liên kết không tự động bị lưu trữ hay khôi phục theo.

## Xóa vĩnh viễn

Xóa vĩnh viễn thực hiện đồng thời: xóa thiết bị MSM; xóa dòng hiệu chuẩn mới nhất đang mở hoặc đang nháp của máy; xóa thiết bị MSA liên kết cùng phán định MSA của năm hiện tại. Các dòng lịch sử hiệu chuẩn đã phán định chốt vẫn còn trong bảng lịch sử, không bị xóa theo.
