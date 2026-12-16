---
id: machine-detail-calibration
title: Chi tiết thiết bị, hiệu chuẩn và phán định
aliases: [chi tiết thiết bị, màn hình hiệu chuẩn, phán định kết quả, lưu nháp phán định, không đạt phải hiệu chuẩn lại, ngày hiệu chuẩn lại, quy trình hiệu chuẩn, calibrate, judge, lịch sử hiệu chuẩn, hiệu chỉnh thiết bị, record sheet]
url: /app/msm-machine/msm-machine-list/msm-machine-detail
chat: write
tools: [get_machine_detail, propose_record_calibration, propose_judge, propose_calibration_from_certificate]
sources: [04_HUONG_DAN_SU_DUNG_HDSD.md §2.3, pages/msm-machine/msm-machine.js:95, 170]
verified_at: 2026-11-05
---

## Đường dẫn

Mở từ một dòng trên danh sách thiết bị đo; đường dẫn `/app/msm-machine/msm-machine-list/msm-machine-detail`. Màn hình gồm thông tin chung và thông số kỹ thuật, các nút Hiệu chuẩn và Phán định, cùng bảng lịch sử hiệu chuẩn và phán định.

## Quy trình hai bước

Bước Hiệu chuẩn đi trước: nhập đơn vị hiệu chuẩn, ngày hiệu chuẩn, người quản lý, hạn hiệu chuẩn kỳ tới (hệ thống gợi ý bằng cách cộng chu kỳ vào hạn hiện tại, và hạn kỳ tới phải lớn hơn hạn hiện tại), kèm file chứng chỉ và phiếu ghi chép kết quả; phiếu ghi chép là bắt buộc khi máy được đánh dấu cần hiệu chuẩn có sheet. Sau khi lưu hiệu chuẩn, trạng thái hiệu chuẩn của máy chuyển sang Đang hiệu chuẩn.

Bước Phán định chỉ thực hiện được khi đã nhập hiệu chuẩn trước đó; chọn kết quả Đạt hoặc Không đạt, người phê duyệt là tài khoản đang đăng nhập.

## Lưu nháp

Bật lưu nháp khi lưu phán định: bản ghi chỉ được lưu tạm, chưa xuất hiện trong bảng lịch sử và hạn hiệu chuẩn của máy chưa được chuyển sang kỳ mới. Muốn chốt kết quả, mở lại phán định, tắt lưu nháp rồi bấm Lưu.

## Không đạt

Chọn Không đạt và lưu chính thức: hệ thống bắt buộc nhập ngày hiệu chuẩn lại (phải lớn hơn ngày hiện tại và lớn hơn hạn hiệu chuẩn hiện tại); lần không đạt được giữ trong lịch sử để lưu vết; hệ thống tạo một dòng chờ hiệu chuẩn mới với hạn bằng ngày hiệu chuẩn lại và máy giữ trạng thái Đang hiệu chuẩn.
