# Kiểm chứng local PCA trên native 7B

Đăng ký ngày04/12/2026, Asia/Saigon. Sau khi phép trừ CLS của R25 thất bại, R27 kiểm tra giả thuyết normal có nhiều kiểu bề mặt: mỗi kiểu dùng một PCA riêng, score lỗi là residual tới tổ hợp subspace phù hợp nhất. Đây là phép thử development trên hai nhóm pilot cũ, chưa xác nhận thứ hạng private.

## Cấu hình đã khóa

- `sheet_metal` và `wallplugs`, cùng64 normal gốc của R20/R25, seed0, checkpoint7B cũ, block38/39, native grid chữ nhật, exact H100 và F64 PCA99%.
- K=4 cố định; lấy256 patch/ảnh để fit centroid ở block38, farthest-first seed0 rồi25 vòng Euclidean Lloyd. Lượt thứ hai phân toàn bộ patch normal, tích lũy Chan moments riêng cho từng layer/cụm. Mỗi cụm cần≥4097 patch và≥8 ảnh gốc đóng góp.
- Hai layer dùng cùng assignment khi fit và cùng component khi query. Sau chuẩn hóa residual từng layer, lấy mean theo layer trong mỗi component rồi min theo component. Các P95 và ngưỡng mask chỉ lấy từ validation normal.
- Đối chứng giữ nguyên PCA/normalization/map H100 của R25. Encoder chạy lại phải phát lại global maps với relative RMS≤1e−5; B và tổ hợp global phải phát lại AU-PRO tới1e−10, cùng số đếm mask gốc.
- Giữ bonus R20 `B + .1*clip(PCA-1,0,3)*(B>=1)` và morphology cũ. Không chọn K, category weight hoặc cutoff theo điểm public.

Primary: macro AU-PRO tăng≥0,015, worst category≥−0,02, regular/shift không giảm. Chỉ đủ điều kiện thử mở rộng nếu SegF1/ClassF1 cũng không giảm và FPR ảnh normal không tăng. Paired bootstrap10.000 lần theo vật thể gốc, giữ các capture cùng nhau, seed20261204. Không chọn seed hoặc checkpoint bằng nhãn public.

## Nguồn kỹ thuật và giới hạn

[LocalSubspaceAD](https://arxiv.org/html/2611.32424v1) dùng k-means/PCA riêng và min residual. Biến thể DINOv3 của bài giữ cùng component qua các layer. Bản R27 của dự án dùng7B, K4, không xoay ảnh và chuẩn hóa P95 như đối chứng; không tái lập cấu hình K128/backbone/pooled-noise normalization của bài. Kết quả CNN local PCA R8 đã âm tính; chưa có bằng chứng cho cấu hình7B mới trước phép thử này.

Smoke chỉ dùng normal để kiểm H100/backend, native geometry, bản đồ global, K1 so với4 subspace trùng nhau, fixture4 cụm tách biệt và chi phí head. Sau smoke, cả hai nhóm phải qua fit/coverage/numerical/calibration gates trước public.

## Ngân sách và trạng thái

Trần **5 USD, account1**. Trước launch cần gross hiện tại +5 USD cap +1 USD dự phòng không vượt trần chính25 USD. Worker giữ slot trước mọi cuộc gọi; timeout300s smoke,600s/nhóm fit+calibration,600s/nhóm query,600s/nhóm CPU metric. Không retry slot đã bắt đầu; reservation thiếu receipt vẫn giữ lại để kiểm tra.

Đăng ký nguồn/cấu hình và10 kiểm thử local trước launch. Kết quả, source SHA, chi phí và shutdown receipt được bổ sung khi hoàn tất. Production, baseline, recipe và lần nộp private giữ nguyên; rice M02 gate vẫn FAIL.
