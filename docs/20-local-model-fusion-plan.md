# Kết hợp mô hình cục bộ và hiệu chuẩn điểm bất thường

Cập nhật **03/12/2026**, Asia/Saigon.

**Cập nhật sau kiểm chứng:** các adaptation PCA/OAS trên CNN và full whitening KNN trong kế hoạch này đã chạy và không đạt gate; xem [vòng scorer](../reports/28-native-normal-scorer-pilot.md) và [vòng metric](../reports/29-native-whitened-knn.md). Không tiếp tục xem chúng là ứng viên cải thiện đã được ủng hộ. [Phương án nghiên cứu hiện tại](21-paper-guided-improvements.md) chuyển ưu tiên sang feature, ngữ cảnh và tính khả thi của backbone 7B; các bước dưới đây giữ vai trò ghi lại thiết kế ban đầu.

Ưu tiên tiếp theo là **mô hình hóa normal theo từng nhóm đặc trưng ở độ phân giải native**, rồi kết hợp với tín hiệu DINO sau khi hiệu chuẩn trên ảnh normal đầy đủ. Chẩn đoán mới xác nhận DINO có giá trị: CNN riêng đạt AU-PRO macro 0,51318; CNN+DINO đạt 0,62070; CNN+PCA đạt 0,46929 trên cùng hai nhóm. Giữ DINO trong đối chứng tiếp theo và đổi scorer trước khi ghép thêm nhánh. Xem [báo cáo đóng góp từng nguồn](../reports/27-frozen-fusion-source-contributions.md).

## Những kết quả chi phối lựa chọn

| Bằng chứng trong dự án | Hệ quả thực tiễn |
|---|---|
| Thay DINO bằng PCA trong phép max với CNN làm AU-PRO macro hai nhóm giảm 0,62070 xuống 0,46929 | Phải tách ảnh hưởng của việc mất DINO khỏi ảnh hưởng của PCA; chưa nên quét trọng số ghép |
| PCA tốt hơn KNN cùng tập đặc trưng nhưng vẫn dưới đối chứng có CNN | Có thể đổi mô hình phân bố normal; chưa có cơ sở thay toàn bộ hệ thống bằng PCA hiện tại |
| Can có vùng lỗi rất nhỏ; PCA và KNN DINO hiện tại gần zero | Cần đo nhánh chi tiết native riêng, giữ khác biệt giữa độ phân giải ảnh và độ phân giải feature |
| Decoder vector có thể qua crop nhưng báo giả tăng khi phủ toàn ảnh normal | Phủ đủ cửa sổ và hiệu chuẩn full frame phải đi trước việc tăng capacity hoặc số epoch |
| Nếu ghép cache CNN với dữ liệu head hiện tại, 16/32 ảnh head_train mỗi nhóm đã thuộc bank CNN | Bộ ghép mới cần bank chung loại trừ ảnh dùng học head hoặc điểm tính theo từng fold |

Các kết quả này thuộc tập public đã dùng nhiều lần. [Báo cáo 23](../reports/23-trained-vector-residual-pilot.md), [25](../reports/25-subspace-map-pilot.md), [26](../reports/26-pca-native-cnn-fusion.md) cung cấp đối chứng và phạm vi đánh giá. Sự trùng bank ở hàng cuối là vấn đề của **phép ghép có học được đề xuất**, không phải kết luận R4 từng dùng bank CNN đó.

Mục tiêu AU-PRO top 100 của bảng MVTec AD2 chung khó hơn việc tăng nhẹ SegF1: snapshot 03/12 cho thấy v6 còn thiếu 14,28 điểm AU-PRO private. Mốc này chỉ dùng lập ưu tiên; xem [snapshot và cách xác định bảng](../reports/24-mvtec-leaderboard-targets.md).

## Hướng một là normal cục bộ trên đặc trưng native

[LocalSubspaceAD, bản công bố 24/11/2026](https://arxiv.org/html/2611.32424v1) dùng phân cụm đặc trưng normal và PCA riêng từng cụm. Nghiên cứu còn cảnh báo chuẩn hóa nhiễu riêng từng cụm có thể làm giảm mạnh chất lượng. Kết quả của bài thuộc MVTec AD, VisA và Real-IAD, chưa chứng minh hiệu quả trên AD2.

**Phép thử phù hợp với cache của dự án:** dùng 65.536 vector CNN 512 chiều trước bước chọn coreset, lấy đều 1.024 vị trí từ mỗi ảnh normal của R3. Đây là thay đổi do dự án đề xuất trên WRN native, không phải tái lập cấu hình backbone của bài báo. So sánh ba scorer trên cùng vector và cùng tập normal:

1. KNN hiện tại làm đối chứng.
2. Một PCA toàn cục để tách lợi ích của PCA khỏi lợi ích của phân nhóm.
3. Tám nhóm đặc trưng, mỗi nhóm một PCA, seed cố định, giữ 99% phương sai.

Với vector query `x`, trung bình `mu_k` và basis trực chuẩn `U_k`, scorer thứ ba dùng:

```text
r_k = (x - mu_k) - U_k @ (U_k.T @ (x - mu_k))
score_local(x) = min_k ||r_k||²
```

Fit bằng float64, query theo chunk; không tạo ma trận toàn bộ query × toàn bộ bank. Đăng ký giới hạn rank nhỏ hơn số chiều để tránh residual bằng zero do giữ đủ basis. Kiểm tra trực chuẩn, hữu hạn, đẳng thức năng lượng và một vector probe trực giao. Cụm không đủ 512 mẫu làm dừng bước fit để sửa protocol trước khi đọc public; không tự đổi số cụm theo điểm public.

Cache CNN hiện có đủ để **fit** mô hình và kiểm tra số học bằng CPU. Nó không chứa toàn bộ vector query của ảnh validation/public, vì vậy chưa đủ để suy ra điểm chính xác mới: vẫn cần một lượt trích feature GPU. Cache R5 chỉ có bản đồ PCA/KNN cũng không cho phép tính scorer cục bộ mới.

Hiệu chuẩn bằng validation normal với toàn bộ khung ảnh, không dùng điểm fit trên chính các vector tạo PCA. Đo riêng normal regular và normal bị biến đổi ánh sáng được tạo từ cùng ảnh. Chỉ sau khi scorer qua các kiểm tra normal mới mở public. Đánh giá nhánh riêng trước, rồi mới thử kết hợp; nếu nhánh không có giá trị bổ sung, dừng việc ghép nhánh đó.

Rủi ro chính là nhóm đặc trưng không tương ứng với vùng vật lý và phép min có thể cho lỗi khớp với một nhóm không liên quan. Cách kiểm tra là thống kê nhóm được chọn theo ảnh và vị trí bằng dữ liệu normal. Ràng buộc vị trí hoặc truy hồi ảnh là một thử nghiệm riêng sau đó.

## Hướng hai là ghép sau khi chuẩn hóa phần đuôi normal

Đối chứng ban đầu giữ `B = max(CNN, DINO)` để phép thử đo đúng giá trị của nhánh mới. Tuy nhiên, chẩn đoán CNN riêng có thể cho thấy chính đối chứng này cũng cần thay đổi; không mặc định max luôn hữu ích.

Chuẩn hóa bằng P95 chỉ cố định một phân vị. Hai nhánh cùng P95 vẫn có thể có phần đuôi rất khác nhau ở vùng FPR nhỏ mà AU-PRO@0,05 quan tâm. Đây là giả thuyết cần kiểm tra, chưa phải nguyên nhân đã được xác nhận của lần ghép thất bại.

Đề xuất chuẩn hóa từng nhánh bằng phân bố điểm normal từ các ảnh calibration độc lập với bank:

```text
p_j(s) = (1 + số điểm calibration normal >= s) / (n_j + 1)
u_j(s) = -log(p_j(s))
```

Lấy số lượng vị trí bằng nhau mỗi ảnh, lưu seed và SHA danh sách ảnh, dùng tập calibration tách theo ảnh gốc. Đây là phép đổi thang điểm thực nghiệm; tương quan giữa các pixel và illumination shift không cho phép gọi nó là bảo đảm conformal.

Sau đó đăng ký **một** công thức bổ sung có giới hạn:

```text
B = max(u_CNN, u_DINO)
gate = sigmoid((B - tau_B) / T)
F = B + alpha * min(max(u_local - tau_local, 0), cap) * gate
```

Các hằng số được chốt bằng normal và synthetic trước khi đọc điểm public; không quét trọng số theo AU-PRO public. Cần chạy đối chứng được chuẩn hóa giống hệt để tách lợi ích của hiệu chuẩn khỏi lợi ích nhánh mới. `F >= B` theo từng pixel **không bảo đảm** AU-PRO tăng: thứ tự pixel vẫn thay đổi. Gate cũng có thể bỏ lỡ lỗi chỉ nhánh mới nhìn thấy, nên cần xem riêng phần phát hiện bổ sung trong chẩn đoán.

R5 chưa lưu bản đồ PCA validation đủ để dựng phân bố calibration này. Phải tính và lưu lại chúng, không nội suy CDF từ một giá trị P95.

## Hướng ba là tham chiếu normal có ngữ cảnh

[Cascade Patch Retrieval](https://arxiv.org/abs/2308.06748) truy hồi ảnh normal gần query trước, rồi tìm patch tại vùng hình học tương ứng. [Mã chính thức](https://github.com/flyinghu123/CPR) có cả huấn luyện metric và thành phần foreground. Cấu hình của dự án dưới đây chỉ mượn nguyên lý truy hồi, không được gọi là tái lập CPR.

Với sheet_metal và wallplugs, lưu ID ảnh nguồn và tọa độ chuẩn hóa của từng vector normal. Dùng mô tả ảnh normal để chọn tám ảnh tham chiếu, tìm patch trong lân cận tọa độ bán kính 0,15. Giữ nhánh KNN toàn cục để tránh mất coverage; chưa đưa SAM hay metric network vào vòng đầu. Nếu layout không ổn định trên normal holdout, dừng ràng buộc vị trí trước khi mở public.

Cách này trực tiếp kiểm tra giả thuyết lỗi đang bị khớp với một vùng normal không liên quan. Nó cần vector query và metadata nguồn của bank; các bản đồ điểm đã lưu không đủ. Bộ chọn ảnh tham chiếu không được dùng ground truth, nhãn capture lỗi hoặc thống kê từ tập private.

## Các phương án dự phòng

**Gaussian có covariance shrinkage trên CNN native.** [PaDiM](https://arxiv.org/abs/2011.08785) cho cơ sở về phân bố Gaussian của patch CNN; [OAS trong scikit-learn](https://scikit-learn.org/stable/modules/generated/oas-function.html) cung cấp cách làm covariance ổn định hơn. Thử nghiệm pooled covariance từ cache 512 chiều là một adaptation, khác covariance theo vị trí của PaDiM. Chạy `score = (x-mu).T @ inverse(Sigma_shrunk) @ (x-mu)` như một đối chứng scorer rẻ, không mặc định việc khuếch đại chiều ít phương sai sẽ tốt cho illumination shift.

**PCA xác suất** có thể cộng năng lượng latent theo eigenvalue với residual ngoài subspace. Tuy nhiên, bằng chứng ablation về mô hình xác suất trong LocalSubspaceAD làm phương án này kém ưu tiên hơn residual cục bộ. Nó cũng cần query feature mới; không thể dựng từ hai bản đồ KNN/PCA đã mất thông tin vector.

**Native DINOv3 7B theo RIIPS** là hướng đổi backbone có cơ sở tham chiếu trên AD2. [Mã tham chiếu](https://github.com/riips/VAND4.0_IndustrialTrack_Regular) và [audit nguồn hiện có](../reports/studies/modal/subspace-source-audit/sources.json) khác pilot H+ của dự án về backbone, layer, độ phân giải và mẫu fit. Trước tiên kiểm quyền tải checkpoint, pin revision/SHA và profile ảnh normal lớn nhất; cấu hình tham chiếu dùng GPU khoảng 46 GiB không phải bằng chứng về VRAM tối thiểu. Chỉ mở rộng khi fit, inference và chi phí một ảnh đều nằm trong ngân sách đăng ký.

## Điều kiện trước khi huấn luyện bộ ghép hoặc decoder mới

Bank của **mọi** supplier phải loại trừ ảnh dùng học hoặc chọn checkpoint của head; bank DINO full train cũng cần xét lại, không chỉ CNN. Giữ bank cố định qua bước đánh giá đầu tiên để tránh thay đổi phân bố khoảng cách sau khi fit head. Nếu dùng cross fitting, lưu fold theo ảnh gốc và áp dụng chung cho CNN, DINO, PCA cùng mọi biến thể ánh sáng của ảnh đó.

Với decoder, lấy nhiều cửa sổ thay đổi vị trí theo epoch và phủ đủ cửa sổ ở normal holdout. Hiệu chuẩn trên full frame với cùng quy tắc ownership của inference. Kiểm tra riêng artifact do đường ghép cửa sổ và ảnh gain normal. Chỉ khi bước này ổn mới thêm synthetic hoặc tăng head; báo cáo trước đã cho thấy huấn luyện 1.000 bước không tự giải quyết được false positive.

## Thứ tự và giới hạn tài nguyên đề xuất

| Bước | Nội dung và điều kiện chuyển bước | Trần USD |
|---|---|---:|
| Chẩn đoán đã đăng ký | CNN riêng, replay hai phép ghép cũ, đóng góp TP/FP; CPU, không chọn model mới | 0,25 |
| Fit normal từ cache | PCA toàn cục, PCA cục bộ cố định và covariance shrinkage; chỉ số học/normal, chưa mở public | 0,75 |
| Pilot query native | Trích feature normal/public một lần, dùng chung các scorer đã khóa; chỉ hai nhóm ban đầu | 2,00 |
| Hiệu chuẩn và một phép ghép | Chỉ chạy nếu nhánh riêng có tín hiệu bổ sung; calibration ảnh gốc tách bank, full frame | 2,00 |
| Xác nhận tám nhóm | Một ứng viên đã khóa; replay v6/LR2 thật và kiểm các nhóm ngoài pilot | 6,00 |

Chỉ bước chẩn đoán 0,25 USD đã được chạy và hoàn tất trong lượt này, với ước tính CPU hoạt động 0,03464 USD và không còn task. Các trần sau là kế hoạch, chưa phải tiền đã đặt giữ hoặc cam kết kết quả. Account 3 đã có các cap đăng ký tổng 15,25/24 USD sau chẩn đoán; bước fit normal 0,75 USD sẽ nâng tổng cap lên 16 nếu được đăng ký. Các bước GPU sau cần kiểm số dư, ledger và giá live của tài khoản được chọn; không coi tổng credit năm tài khoản là ngân sách của một job.

Mỗi pilot mới cần so với đối chứng thực sự cùng feature/bank. Gợi ý gate đăng ký trước public: macro AU-PRO tăng ít nhất 0,015; nhóm kém nhất không giảm quá 0,02; macro regular và shift không giảm. Ở vòng tám nhóm, kiểm thêm ClassF1/SegF1 với mask recipe cố định và bootstrap theo ảnh gốc, giữ các capture của cùng vật thể trong cùng nhóm resample. Các gate này là tiêu chí kỹ thuật đề xuất, không phải bảo đảm top 100.

Public đã được dùng để phát triển, nên bootstrap chỉ mô tả độ bất định của phép so sánh đó. Cần đối chứng v6 thực, split chưa dùng nếu còn và một lần đánh giá private khi ứng viên đã khóa để quyết định phát hành. Historical rice replay vẫn chưa đạt; không gọi các pilot hiện tại là tái lập đầy đủ v6.
