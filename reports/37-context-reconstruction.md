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

## Smoke đã hoàn thành và đăng ký R33

R32 **PASS**, app stopped/0 task. Cả hai head có6.838.784 tham số. Teacher warm metal1,232–1,258s, wall1,463–1,470s; ba paired optimizer steps sau warm-up chỉ0,0467–0,0476s và0,0508–0,0509s. Peak17,064GiB; PCA map probes và teacher group đầy đủ/cắt ở33 đều RMS0. Kernel attention so dense error1,82e−16; remote gradient pointwise0, contextual6,76e−7. Sáu optimizer steps tạm/head giảm loss nhưng không đo generalization; các weights này đã bỏ.

[R33 protocol](../configs/experiments/modal/round8-reconstruction-v1.json) khóa500 bước/head, cùng full-frame original draw và dropout seed, regular-only. Chọn checkpoint riêng theo minimum loss normal8 ảnh ở bước100/200/300/400/500;8 audit chỉ mở sau khi lưu SHA weights. Gate selected/initial loss≤0,6, audit loss≤0,6 và prediction spatial std giữ ít nhất5% teacher ở từng group mean, cả hai arm/cả hai category. Những gate này kiểm learning/noncollapse, không chứng minh phát hiện anomaly.

Thời gian `t=maxcategory(max teacher + max paired head)=1,520984408s`. Timeout train tính trước bằng `ceil60(120+500×1,4×t+7×8×t)=1320s/category`; selection groups cache RAM host theo original,48 ảnh RGB train preload, không cache feature public. Train tối đa hai H100, không retry; soft deadline dừng trước hard timeout60s. Normal/public/score timeout600s/category. Cap mới7,60 USD, reservation dự kiến7,411122 USD theo rate SDK; giữ2 USD dự phòng và gross+cap+reserve≤25 USD trên account3. Cap R320,60 USD riêng đã đóng, không tái dùng slot.

Sau fit/audit, chỉ hiệu chuẩn validation nếu cả hai nhóm/arm qua gate. PCA normal P95 cần khớp≤1e−6. Trước public, mỗi head/PCA replay hai normal maps/group≤1e−5. Public chỉ chấm pointwise/contextual/PCA, cùng ID/order R25 và GT native, AU-PRO@0,05. Primary contextual−pointwise macro≥0,01, worst≥−0,01, regular/shift không giảm; đồng thời contextual−PCA macro≥0,015, worst≥−0,02, regular/shift không giảm. Chưa có mask/F1/fusion mới; chỉ khi standalone đạt mới đăng ký phép so F7 phát lại thật. Không chọn category, checkpoint hoặc hệ số theo public.
