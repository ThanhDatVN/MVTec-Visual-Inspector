# Dự đoán chéo layer bằng decoder mining có đối chứng

08/12/2026, Asia/Saigon. R65/R71 dùng reduced-rank ridge. Kết quả của nó không bao phủ decoder phi tuyến đã có bằng chứng từ hard-mining cũ. Theo [FGCP](https://arxiv.org/html/2611.08140v1), source và target là các vai trò riêng; ở đây R60 đã đo trực tiếp layer17 nhạy chi tiết hơn trên native7B. Vì vậy có thể kiểm tra33→17 so17→17 bằng cùng decoder/mining đã hoạt động trong dự án.

R74 chỉ mở nếu R71/R73 không có eligible pilot; nếu có winner, tiền được ưu tiên cho full-eight/seed confirmation của winner. Profile dùng account1, cap1,35 USD, giữ1,7 USD cho một public follow-up,0,2 egress và2 overhead; meter live cộng các envelope phải≤30. Một H100900 giây, không retry; dữ liệu/checkpoint đã cache từ R3 trên account1, kiểm SHA của mọi normal trước forward.

Hai arm dùng cùng pointwise decoder6,84M, weights khởi tạo, dữ liệu48/8/8,500 steps, optimizer và mining gradient gốc. Source đơn được nhân đôi thành hai input groups; layer17 target được nhân đôi cho hai output groups ở cả hai arm. Đây là đối chứng hướng truyền với một kiến trúc có sẵn, không gọi là tái lập MLP của FGCP. Chọn checkpoint chỉ bằng selection8 normals; audit8 mở sau khi khóa weights. Toàn bộ validation/good ngoài fit dùng normal P95.

Gate loss/collapse, bộ nhớ và numericalF32/F64 được ghi trước trong [config](../configs/experiments/modal/round74-directed-mining-normal-v1.json). Synthetic checkerboard/lighting được báo riêng, không dùng thay AU-PRO hoặc để chọn lại architecture. Chưa mở public RGB, GT hoặc private input. Chỉ normal pass mới được đăng ký một pilot chất lượng self/direct riêng; vẫn cần full-eight và paired seeds trước bất kỳ full private mới.
