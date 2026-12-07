# Normal-only covariance và dự đoán chéo layer

08/12/2026, Asia/Saigon. R62 dừng trước fit do so nhầm variance của token mẫu. R60 trừ mean của token mẫu sau khi đã trừ mean toàn ảnh; R62 chỉ làm bước sau. R65 giữ nguyên gate1e-4 và dùng lại đúng diagnostic của R60. Sai khác cũ đo lại0,000362917/0,000354458 ở layer38/39; bản sửa2,90e-6/2,43e-6. Hai source và lượt lỗi được giữ riêng, không sửa lịch sử.

R65 hoàn thành179 forwards trong300,08 giây trên H100 account3. Hai nhóm pilot sheet_metal/wallplugs dùng train64 cũ cho PCA late và đúng48 fit cũ cho hai map tuyến tính. Sáu validation/good ngoài fit dùng cho số học và profile, không có public anomaly, GT hoặc private input. Warm repeat khớp chính xác. F32 score so oracle F64 có RMS tương đối tối đa4,88e-7, dưới gate1e-4. Covariance và fitted binaries đã lưu có SHA trên volume để tránh lặp GPU.

| Nhóm | Fit, giây | Rank raw38/39, EV0,99 | Rank debiased38/39, EV0,99 | Score F64/F32 bốn phương pháp, khoảng giây |
|---|---:|---|---|---|
| sheet_metal | 84,19 | 781/518 | 1463/1167 | 0,0477/0,0378 |
| wallplugs | 100,46 | 1057/789 | 1351/1158 | 0,0549/0,0447 |

Khử nuisance làm tăng rank cần để giữ99% variance. Vì vậy một gain ở EV0,99 sẽ lẫn hiệu ứng tăng capacity. Phép thử public kế tiếp cần rank/cost đối chứng thay vì gán mọi gain cho debias.

| Nhóm | Synthetic increment raw/debiased | Synthetic increment self/directed | Lighting change self/directed |
|---|---|---|---|
| sheet_metal | 0,00682/0,00716 | 0,10006/0,06760 | 0,01630/0,02810 |
| wallplugs | 0,06167/0,06454 | 0,33530/0,21850 | 0,02035/0,02426 |

Synthetic increment là median của mean score tăng tại token có perturbation, chia RMS score normal riêng của cùng phương pháp; gồm ba kích thước2/4/8 pixel và ba originals mỗi nhóm. Lighting change là RMS thay đổi score toàn ảnh chia RMS normal, median qua ba ảnh. Đây là chẩn đoán tương đối trên checkerboard/lighting cố định, không phải AU-PRO hay calibration FPR.

Directed33→17 và self17→17 dùng cùng reduced-rank ridge estimator, rank256, trace-relative ridge0,001, cùng số tham số lưu trữ và48 ảnh. Directed tăng response synthetic ít hơn self và đổi nhiều hơn khi chiếu sáng trên cả hai nhóm. Probe feature ban đầu chưa chuyển thành lợi ích của scorer tuyến tính. Phép so này không kiểm decoder mining phi tuyến và không chứng minh mọi cross-layer predictor thất bại.

Debiased global tăng response tổng hợp khoảng5%, kèm lighting change tăng nhẹ. Chưa có model nào được chọn từ profile; nếu tiếp tục phải đăng ký riêng bốn nhánh raw/debiased × global/local với estimator/rank đối chứng, và cặp directed/self trước một lượt public development. Không đổi production, gate parity A100 cũ hoặc bản nộp thử hiện có.

[R62 lỗi](studies/modal/round62-normal-mechanisms/status.json), [R65 kết quả](studies/modal/round65-normal-recovery/result.json), [config R65](../configs/experiments/modal/round65-normal-recovery-v1.json).
