# Kiểm tra mean PCA trong F7

Đăng ký ngày 04/12/2026 (Asia/Saigon), sau khi biết R34/R35. R35 cải thiện thành phần PCA ở cả hai nhóm; chưa biết khi ghép vào F7 thì các vùng tăng điểm có còn tác dụng. Một candidate duy nhất giữ nguyên B và policy boost hiện tại, thay supplier PCA bằng mean đã khóa. Đây là phép thử thăm dò trên hai nhóm development đã dùng nhiều lần.

[Protocol](../configs/experiments/modal/round10-balanced-fusion-v1.json): `B+0.1*clip(mean-1,0,3)*(B>=1)`. Gate macro AU-PRO@0,05 tăng ít nhất 0,01; worst-category ≥−0,01; macro regular/shift không giảm. Không quét weight hay chọn policy riêng theo category. Chỉ đọc candidate mean sau khi replay F7 cũ so R29 H100 all/regular/shift sai lệch ≤1e−10. Replay giữ thứ tự R20, native size, label, GT SHA và dtype; không nới tolerance khi lệch.

Export B-only từ account1 có cap mới 0,10 USD; SHA/marker của cache R20 và readback từng array phải đúng. Các NPZ và sidecar chỉ chuyển qua thư mục artifacts bị ignore sang private volume account3, không có RGB, GT hoặc credential. CPU fusion account3 cap mới 0,25 USD, không GPU; từng account phải thỏa SDK gross mới+cap+reserve2≤25 USD. Worker không retry, reservation trước launch, giữ receipt và dừng app sau hoàn tất. Không đổi production, không chấm mask/F1 hay nộp private.

## Chẩn đoán sau khi biết R36 không đạt

R36 hoàn tất, macro0,703441→0,708198, chưa đạt delta0,01; metal+0,014980, wall−0,005466. Trước khi đọc GT attribution mới, đăng ký [chẩn đoán score change](../configs/experiments/modal/round10-boost-diagnostic-v1.json), cap riêng0,15 USD. Chỉ đọc hai map control/candidate đã đóng băng và GT, đưa về native rồi tách change mass/diện tích tăng giảm trên GT/background, normal/anomalous, regular/shift. Không tạo dự đoán, ngưỡng hoặc candidate mới. Chênh meanΔGT−meanΔBG chỉ là diagnostic tương phản trung bình, không phải chứng minh nhân quả hoặc thay thế AU-PRO theo region.
