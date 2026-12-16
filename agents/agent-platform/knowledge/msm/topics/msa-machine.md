---
id: msa-machine
title: Danh sách thiết bị MSA
aliases: [thiết bị MSA, danh sách MSA, máy MSA, msa machine, đối tượng đánh giá MSA, chu kỳ định kỳ MSA, kiểu dữ liệu MSA, định lượng định tính, chuyển dữ liệu sang năm mới, roll over, hệ thống đo msa]
url: /app/msm-machine/msa-machine-list
chat: read
tools: [get_msa_plan]
sources: [04_HUONG_DAN_SU_DUNG_HDSD.md §2.7, pages/msm-machine/msm-machine.js:45-320]
verified_at: 2026-11-05
---

## Vị trí và nguồn tạo

Danh sách thiết bị MSA tại `/app/msm-machine/msa-machine-list`, chi tiết tại `/app/msm-machine/msa-machine-list/msa-machine-detail`. Máy MSA có hai nguồn: liên kết tự động từ MSM (khi một máy MSM được tích chọn đánh giá MSA; tên và bộ phận được đồng bộ từ MSM) và tạo trực tiếp trong phân hệ MSA cho các hệ thống kiểm tra tự động, ngoại quan hoặc con người không nằm trong danh mục MSM.

## Thông số phân tích

Ở màn chi tiết cấu hình: đặc tính đo, mẫu đo, mẫu sản phẩm, phương pháp lấy mẫu; kiểu dữ liệu định lượng (thường đánh giá độ chệch Bias, độ tuyến tính, độ ổn định, Gage R&R) hoặc định tính (Go/No-Go hoặc phương pháp khác).

## Đánh giá định kỳ

Khi bật đánh giá định kỳ, chu kỳ 12 tháng cho một kỳ mỗi năm, chu kỳ 6 tháng cho hai kỳ, chu kỳ 4 tháng cho ba kỳ, chu kỳ 3 tháng cho đủ bốn kỳ trong năm.

## Chuyển sang năm mới

Theo tài liệu gốc, hệ thống có chức năng sao chép danh mục máy MSA và lịch kế hoạch sang năm tiếp theo để không phải nhập lại; chức năng chuyển dữ liệu sang năm mới theo tài liệu gốc, chưa xác minh.
