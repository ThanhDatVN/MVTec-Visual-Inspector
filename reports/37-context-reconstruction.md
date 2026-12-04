# Reconstruction có context trên feature nhiều tầng

Ngày04/12/2026, Asia/Saigon. Tiếp theo R30/R31, không kéo dài cấu hình unit-NN đã thất bại. Giữ raw PCA và gói R28 làm đối chứng mạnh; hai nhóm development cũ, không suy ra private rank.

## Cơ chế và đối chứng đã khóa trước GPU

Teacher7B đóng băng, H100/BF16/native pad16 như R25. Lấy các block9/17/25/33; target là mean hai nhóm9/17 và25/33. Decoder bottleneck256 có dropout0,2, bốn block rộng256,8 head, hai output4096 theo nhóm đảo thứ tự semantic. Không có skip trực tiếp từ teacher tới output; không trừ CLS hoặc dùng bank unit-NN. Feature teacher dùng `no_grad`, cho phép decoder backward; group grid giữ chữ nhật.

Hai arm có cùng initialization, state keys và số tham số. Arm contextual dùng positive-kernel global attention; pointwise dùng gated Q/K/V tại từng vị trí, không tương tác token khác. Cùng bottleneck, output/loss và optimizer; mixer khác lớp hàm nên đây là đối chứng operator với capacity tính theo số tham số, chưa phải mọi yếu tố tối ưu được cô lập. Dropout seed ghép theo bước. Loss mean cosine của hai group sau flatten toàn ảnh.

[Dinomaly2](https://arxiv.org/html/2510.17611v3) là cơ sở cho noisy bottleneck, attention khuếch tán và reconstruction theo nhóm. [Mã tác giả đã pin](https://github.com/guojiajeremy/Dinomaly2/tree/d03187ac76e167e81d4711dc0c4ae3bb0c8f5c17) được đọc để đối chiếu; implementation compact của dự án có width/layers/backbone/loss khác. Không chạy trainer upstream vốn đánh giá test định kỳ, không suy grid từ sqrt(N), không gọi đây là tái lập bài báo.

## R32: normal-only smoke

[Protocol](../configs/experiments/modal/round8-reconstruction-smoke-v1.json), cap0,60 USD, account3. Một validation-normal probe cố định mỗi nhóm, cùng probes PCA đã chuyển SHA giữa tài khoản. Tối đa một GPU H100/300s, preflight CPU120s, không retry. Ba bước warm và ba bước đo/head; mọi weights tạm đều bỏ. Không dùng smoke weights để khởi tạo lượt train thật.

Kiểm kernel attention bằng normalized dense attention F64; kiểm gradient từ token xa bằng0 ở pointwise và khác0 ở contextual. So PCA probe với anchor cũ, kiểm feature bốn tầng trong lượt encoder đầy đủ/cắt ở tầng33. Full-frame forward/backward/optimizer phải hữu hạn, teacher không có gradient và loss normal giảm. Gate peak≤60GiB, paired head step≤2,5s, warm teacher≤2,5s. Đây là numerical/profile gate, không chứng minh tránh tái tạo anomaly.

Chỉ sau smoke mới tính cap train từ runtime. Role dự kiến48 original fit,8 chọn checkpoint,8 audit khóa, tách theo original; validation thật chỉ hiệu chuẩn sau khi khóa weights. PCA anchor cũ dùng cả64 ảnh nên không gọi holdout decoder là holdout độc lập của toàn pipeline. Chưa mở public hoặc cấp reservation train ở thời điểm đăng ký R32.
