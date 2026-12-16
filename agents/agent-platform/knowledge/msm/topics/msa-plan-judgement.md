---
id: msa-plan-judgement
title: Kế hoạch và phán định MSA
aliases: [kế hoạch MSA, phán định MSA, msa plan, bốn kỳ MSA, kỳ đánh giá MSA, gage r&r, kết quả kỳ MSA, trạng thái kế hoạch MSA, đánh giá MSA, phán định kỳ]
url: /app/msm-machine/msa-plan
chat: write
tools: [get_msa_plan, propose_msa_period]
sources: [04_HUONG_DAN_SU_DUNG_HDSD.md §2.8, msa-plan-detail.js, MSA_JUDGE_UPDATE_001]
verified_at: 2026-11-05
---

## Vị trí

Kế hoạch và phán định MSA tại `/app/msm-machine/msa-plan`; chi tiết một thiết bị tại `/app/msm-machine/msa-plan/msa-plan-detail`. Bảng hiển thị kế hoạch và kết quả các kỳ đánh giá trong năm (tối đa bốn kỳ, số kỳ theo chu kỳ đánh giá của máy).

## Trạng thái kế hoạch

Hoàn thành khi mọi kỳ đã có ngày thực tế; Quá hạn khi có ít nhất một kỳ đã qua ngày kế hoạch mà chưa có ngày thực tế; Sắp đến hạn khi có kỳ đến hạn trong vòng 45 ngày tới; Sắp tới khi các kỳ còn cách ngày hiện tại trên 45 ngày.

## Phán định từng kỳ

Với mỗi kỳ, người dùng tự chọn một kết quả duyệt (OK) hoặc không duyệt (NG), nhập kết luận dạng text tự do và đính kèm file báo cáo (ví dụ Gage R&R). Giao diện không có thang điểm kiểu một, hai, ba điểm Đạt, Chấp nhận, Không đạt và không tự động tổng hợp kết quả các phương pháp thành kết quả của kỳ; kết quả của kỳ do người dùng tự chọn và lưu thủ công.
