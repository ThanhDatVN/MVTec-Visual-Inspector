# Kiến trúc cải tiến và lộ trình cạnh tranh trên MVTec AD 2

Ngày đối chiếu: **02/12/2026**, Asia/Saigon. Mục tiêu mới của người dùng là ít nhất top 100 bảng
đánh giá. Phạm vi tạm dùng là MVTec AD 2 của dự án; thứ hạng hiện tại và ngưỡng hạng 100 trên
server chưa xác minh được. Nguồn lực đã biết là năm workspace Modal, mỗi workspace 30 USD.

**Đề xuất chính:** phát triển ứng viên v7 dùng DINOv3 đóng băng, tái dựng feature normal bằng
INP-Former, decoder phân vùng từ residual nhiều kênh và nhánh CNN ở độ phân giải gốc. Ưu tiên
SegF1 của mask và khả năng giữ chi tiết nhỏ; duy trì CNN5 hiện có như đối chứng cải thiện map.
Thử từng thay đổi riêng trước khi ghép. Đây là thiết kế v7 đầy đủ, chưa có số đo của toàn kiến trúc.
Các pilot thực thi R1/R2 và kiểm tra ngữ cảnh suy luận được ghi riêng trong
[báo cáo 18](../reports/18-modal-reference-and-residual-pilot.md); chúng không xác lập thứ hạng top 100.

Cập nhật 03/12/2026 sau pilot native: [kế hoạch cải thiện mask](19-mask-improvement-research.md)
ưu tiên bảo vệ component bị erosion xóa hết và decoder từ retrieval residual đủ chiều trước
khi mở rộng reconstruction. Hướng map-only được giữ riêng vì không trực tiếp tăng SegF1.

## 1 Mốc xếp hạng và khoảng cách điểm

VAND 4.0 regular track có **9 bài hợp lệ đầy đủ code và report**, không có mốc hạng 100 trong
bảng tổng kết đó. Hạng cuối dựa trên trung bình **hai thứ hạng SegF1**, mỗi tập lấy macro tám
category; không phải hạng AU-PRO hay trung bình hai giá trị SegF1. Nếu đồng hạng, dùng khoảng
cách private/mixed nhỏ hơn. [Báo cáo chính thức, mục 3.3 và bảng 1](https://arxiv.org/html/2610.04392v1).

| Hệ thống | SegF1 private | SegF1 mixed | Trung bình điểm để tham khảo |
|---|---:|---:|---:|
| v6 của dự án | 53.76 | 51.67 | 52.715 |
| SuperADD | 57.42 | 54.35 | 55.885 |
| ISVL++ | 58.31 | 53.75 | 56.030 |

v6 lấy từ [kết quả server trong repo](../reports/studies/ad2-server/server_means.csv);
hai đối chứng lấy từ bảng 1 của báo cáo trên. v6 thấp hơn SuperADD **3.17 điểm trung bình**,
và nằm giữa mức điểm hạng 2 và 3 trong bảng đã công bố. So sánh này không xác lập thứ hạng
hiện tại hoặc tư cách tham gia cuộc thi. VAND 4.0 đã kết thúc ngày 14/05/2026;
[trang tổ chức](https://sites.google.com/view/vand4-cvpr2026/challenge).

Mốc kỹ thuật đề xuất là **58/55 SegF1**, sau đó thử đạt **60/57**, tương ứng private/mixed.
Đây là mục tiêu thử nghiệm, không phải ngưỡng top 100 đã xác minh hay cam kết đạt điểm.
Khi có đúng URL/filter bảng đang nhắm tới, cần lưu hàng hạng 100, metric dùng sắp xếp,
điều kiện công khai submission và thời điểm chụp bảng để xác định điều kiện đạt mục tiêu.

## 2 Những giới hạn đã đo trong dự án

| Giới hạn | Bằng chứng | Hệ quả thiết kế |
|---|---|---|
| Map tốt hơn chưa làm mask tốt hơn | Pilot CNN5 tăng AU-PRO 0.5218 → 0.5725 nhưng F1 3σ giảm 0.4550 → 0.2935 | Đánh giá riêng decoder mask và hiệu chuẩn; không chọn model chỉ bằng AU-PRO |
| Thông tin đã mất trước head | Head hiện chỉ thấy 2 hoặc 5 bản đồ khoảng cách; token DINO ở scale 0.625 phủ khoảng 25.6 pixel gốc | Cần feature nhiều kênh và tín hiệu CNN có stride nhỏ |
| `can` gần như chưa có mask hữu ích | SegF1 development all khoảng 0.00086 | Ưu tiên giữ chi tiết nhỏ và giảm nhiễu cạnh/phản xạ |
| Quyết định ảnh từ mask yếu | Mask v5 báo lỗi 20/20 normal `fruit_jelly` trong follow-up | Báo FP/TN và calibration riêng; ClassF1 cao không thay thế được khả năng phân biệt |
| Ngưỡng dễ quá khớp development | SegF1 v6 public proxy cao hơn server khoảng 8–9 điểm | Chọn ngưỡng bằng normal/synthetic holdout, tránh thêm vòng quét trên public |
| Tái lập lịch sử còn sai số | 7/8 category qua gate M02, `rice` lệch AU-PRO −0.003054 | Dùng control A10 học lại cùng pipeline cho vòng mới; giữ gate lịch sử failed |

Nguồn nội bộ: [phân tích hệ thống](../reports/00-final-report.md#6-technical-analysis),
[M02](../reports/16-modal-full-bank-baseline.md), [pilot và follow-up](../reports/17-modal-matched-head-pilot.md).

Macro chia đều cho tám category. Tăng **10 điểm phần trăm** trên một category nâng macro
**1.25 điểm**, nếu bảy category còn lại giữ nguyên. Ví dụ `can` từ 0.00086 lên 0.30 sẽ cộng
khoảng **3.74 điểm macro development**. Đây chỉ là phân tích dư địa; chưa chứng minh có thể
đạt 0.30 hay chuyển gain đó sang private.

Tăng ngân sách cho một CNN lớn hơn trên cùng năm score map khó giải quyết phần thông tin
đã bị nén mất. CNN5 vẫn có giá trị làm map-only control, nhưng giữ nguyên mask sẽ giữ nguyên
SegF1 và không trực tiếp giải quyết metric xếp hạng của VAND 4.0.

## 3 Các hướng từ nghiên cứu và mã nguồn

| Hướng | Bằng chứng đã kiểm tra | Cách áp dụng |
|---|---|---|
| SuperADD | DINOv3, tiled retrieval, bank normal và mask hình thái; có code cùng bank công bố | Chạy đối chứng chính thức để tìm khoảng cách do triển khai trước khi thêm model |
| ISVL++ | Code có INP-Former DINOv3 và ResidualSegHead nhận residual feature nhiều kênh | Hướng chính cho mask học được |
| INP-Former và Dinomaly | Tái dựng feature với bottleneck thay vì tái dựng RGB từ đầu | Đối chứng normal-only, giảm phụ thuộc synthetic |
| GLASS | Sinh anomaly kết hợp feature và ảnh, hướng tới cả lỗi yếu | Thử sinh lỗi tổng hợp phong phú hơn, kiểm soát mức perturbation |
| MEBin và RoBiS | Nhị phân hóa thích nghi; RoBiS thêm SAM để tinh chỉnh | Nhánh hậu xử lý chi phí nhỏ trước khi cân nhắc SAM |
| SubspaceAD và LocalSubspaceAD | Residual PCA toàn cục hoặc nhiều subspace cục bộ | Đối chứng thống kê chi phí thấp trên feature mới |

SuperADD có code và bank cho từng category. Cấu hình công bố dùng gain **1.421**, khác gain
1.3 của v5; paper giữ 1/8 train để tính ngưỡng. Cần đối chiếu cả preprocessing, checkpoint,
tiling và bank, không chỉ đổi gain.
[Paper](https://arxiv.org/html/2605.14808v1),
[code và bank](https://github.com/LukasRoom/SuperADD),
[config](https://github.com/LukasRoom/SuperADD/blob/main/config.json).

Trong code ISVL++, residual gồm **độ lệch tuyệt đối từng kênh feature và một kênh cosine
distance**. Head chiếu kênh, tích hợp các tầng rồi upsample thành mask; đây là khác biệt
kiến trúc đáng thử so với CNN5 chỉ nhận các score vô hướng.
[ResidualSegHead và build_residual_features](https://github.com/ISVL119/isvl-plusplus/blob/main/models/uad2.py).
Repo có hướng dẫn checkpoint và cảnh báo ngưỡng có thể khác giữa GPU.
[Hướng dẫn tác giả](https://github.com/ISVL119/isvl-plusplus).

INP-Former dùng prototype rút từ từng ảnh để hướng dẫn tái dựng normal. Dinomaly dùng
bottleneck nhiễu và tái dựng lỏng nhằm hạn chế identity shortcut, tức decoder sao chép cả
anomaly. [INP-Former](https://arxiv.org/abs/2503.02424),
[Dinomaly](https://arxiv.org/html/2405.14325v4).

Không chuyển thẳng điểm trên MVTec AD classic sang AD 2. Một nghiên cứu tái lập INP-Former
tháng 11/2026 ghi nhận suy giảm mạnh trên AD 2 khi resize toàn ảnh xuống 392; số prototype
phù hợp cũng thay đổi. [Nghiên cứu tái lập, mục 5–7](https://arxiv.org/html/2611.01230v1).
Đây là lý do giữ tiling và thử chi tiết nhỏ ngay từ pilot.

SubspaceAD có code chính thức. LocalSubspaceAD, preprint ngày 24/11/2026, dùng k-means và
PCA theo cụm, nhưng kết quả few-shot trên AD/VisA/Real-IAD chưa xác lập SegF1 AD 2.
[SubspaceAD](https://github.com/CLendering/SubspaceAD),
[LocalSubspaceAD](https://arxiv.org/html/2611.32424v1).
Tương tự, HiFRA-AD báo AD 2 với **AU-PRO@0.30**; không dùng số đó làm đối chứng trực tiếp
cho AU-PRO@0.05 của dự án. [Bài báo và phạm vi đánh giá](https://www.mdpi.com/2073-8994/18/11/1922).

## 4 Kiến trúc v7 đề xuất

```mermaid
flowchart TD
    I[Ảnh gốc và các tile phủ kín biên] --> D[DINOv3 đóng băng]
    D --> K[Retrieval normal theo các tầng]
    D --> P[INP extractor và decoder tái dựng normal]
    P --> R[Residual nhiều kênh và cosine distance]
    I --> C[CNN đóng băng trên tile native stride 4 và 8]
    C --> N[Feature chi tiết và residual retrieval cục bộ]
    R --> H[Decoder phân vùng nhẹ tích hợp feature]
    K --> H
    N --> H
    H --> M[Logit mask và hiệu chuẩn normal synthetic]
    M --> B[Mask nhị phân cho SegF1]
    H --> A[Map liên tục cho AU PRO]
    K --> A
```

Đây là kiến trúc đề xuất riêng cho dự án, không phải kiến trúc nguyên bản của một paper.
Từng category dùng cùng cấu trúc và hyperparameter; bank hoặc trọng số có thể fit riêng
trên normal của category đó. Không định tuyến category sang các chuyên gia khác nhau.

### 4.1 Tái dựng feature và decoder mask

Giai đoạn đầu đóng băng DINOv3 H+, học INP extractor/bottleneck/decoder trên normal. Khởi đầu
từ cấu hình của reference ISVL++ thay vì dựng lại nhiều cơ chế cùng lúc. Tạo residual giữa
encoder và decoder ở nhiều tầng; khi thêm nhánh retrieval, giữ residual độc lập để biết gain
đến từ tái dựng hay từ bank.

Giai đoạn sau giữ cố định backbone và phần tái dựng, học head mask bằng normal cùng lỗi
tổng hợp. Head nhận tensor residual, thêm feature CNN chi tiết khi nhánh 4.2 đã qua pilot.
Phiên bản tiết kiệm dự kiến chiếu mỗi nhóm residual về 128 kênh, tích hợp bằng conv 3×3 và
upsample có skip feature CNN. Nhắm dưới 10 triệu tham số cho **head mask mới**; giới hạn này
không bao gồm INP decoder hay backbone. Cấu hình reference giữ nguyên để đối chứng.

Khởi đầu loss BCE + Dice; so sánh một ablation thêm boundary loss nếu synthetic holdout còn
mất biên. Hệ số loss và ngưỡng chọn trên holdout theo ảnh gốc, rồi khóa trước khi chấm public.
Loss thấp trên synthetic không đủ quyết định thắng: pilot cũ đã cho thấy điều ngược lại.

Các feature nhiều kênh **không có trong cache M03 hiện tại**, vốn lưu distance map. Phải tạo
cache mới hoặc chạy backbone online; không gọi việc dùng lại năm score map là thử kiến trúc này.

### 4.2 Nhánh CNN ở độ phân giải gốc

Dùng WRN50 hiện có làm mốc, lấy feature nông ở stride 4/8 trên tile **native**, khởi đầu tile
768, overlap 128. Khác biệt so với resize toàn ảnh lên long side 1280 là giữ độ phân giải trên
trục ngắn và kích thước scratch theo pixel gốc. Thử nhánh này độc lập trên `can` và
`sheet_metal`, cùng một cấu hình cho cả hai.

Giữ một bank normal nhỏ cho từng mức, khởi đầu tối đa 30k vector/mức, streaming ứng viên.
Score retrieval và feature nông cấp cho decoder; không mặc định lấy max của thêm một map
chưa hiệu chuẩn, vì nhiễu phản xạ của nhánh mới có thể làm FP tăng. Khi ghép, so sánh decoder
chỉ residual DINO với decoder thêm CNN bằng cùng dữ liệu và cùng crop sequence.

Nếu dùng ROI để tiết kiệm, phải đo recall của proposal trước: hệ thống hiện bỏ sót `can`, nên
chỉ lấy các đỉnh của DINO có thể không bao giờ nhìn lại vùng lỗi. Pilot giữ phủ kín ảnh; chỉ giảm
phủ sau khi chứng minh proposal giữ được lỗi nhỏ và lỗi ở biên.

### 4.3 Synthetic và hiệu chuẩn mask

Giữ stable-v2 làm control. Generator mới dùng quy tắc chung cho mọi category: vùng dạng khối,
đường mảnh, hòa trộn độ tương phản thấp và texture từ normal train. Lưu seed, mask, ảnh nguồn
và tham số. Giữ một họ phép sinh ngoài train để đo khả năng chuyển giao synthetic.

Thử perturbation feature có biên độ bị chặn theo thống kê normal, lấy cảm hứng từ GLASS.
Không diễn giải noise tùy ý là mô hình của mọi lỗi thật.
[GLASS paper](https://arxiv.org/abs/2407.09359), [code tác giả](https://github.com/cqylunlun/GLASS).

ISVL++ sử dụng DTD và anomaly bank. Khi tái lập, phải ghi rõ nguồn ngoài; khi so với generator
normal-only tự xây, giữ riêng hai setting để không quy gain của dữ liệu cho kiến trúc.
Không đưa lỗi thật của target test vào generator.

So sánh mask v5 cố định với ngưỡng head chọn bằng synthetic holdout và một phương án MEBin
khóa trước. Hiệu chuẩn pixel dùng normal validation; có thể điều kiện hóa theo cụm feature
normal thay vì tọa độ tuyệt đối, vì vật thể không đăng ký thẳng hàng. Đây là giả thuyết cần thử,
khác với z-score hoặc trừ median toàn ảnh đã âm trong E22.
[MEBin chính thức](https://github.com/HUST-SLOW/MEBin), [pipeline RoBiS](https://github.com/HUST-SLOW/RoBiS).

Đánh giá FP theo ảnh và pixel riêng. Nhiều triệu pixel tương quan không tạo ra nhiều triệu
mẫu calibration độc lập. Với 37 ảnh normal, không tuyên bố bảo đảm FPR ảnh 1%; dưới shift cũng
không giữ được bảo đảm chỉ dựa vào calibration regular. Không lặp lại image gate cũ từng làm
mất recall, và không xem SAM là bộ sửa mask mặc định cho scratch nhỏ hoặc vật trong suốt.

### 4.4 Đối chứng PCA cục bộ

Fit PCA trên feature normal, rồi phiên bản k-means + PCA theo cụm. Tính residual với subspace,
chuẩn hóa từ normal holdout. Kiểm tra cả mô hình độc lập và giá trị bổ sung vào decoder.
Giữ quỹ nhỏ: không dùng kết quả few-shot classic làm lý do bỏ toàn bộ retrieval H+ đang tốt.

Hướng này có thể rẻ hơn INP trong fit/scoring, nhưng cần feature vector mới. Nếu không thắng
control trên SegF1 hoặc không đem thêm thông tin ngoài residual hiện có, đóng hướng sau tối đa
hai cấu hình; không tăng số cụm liên tục theo test.

## 5 Các bước thử nghiệm có thể triển khai

| Bước | Công việc | Cấu hình ban đầu và đầu ra | Điều kiện đi tiếp |
|---|---|---|---|
| R0 | Khóa đích xếp hạng, kiểm tra code/weights reference | Snapshot bảng, metric/rules; receipt checkpoint; lịch sử M02 giữ nguyên | Biết đúng điều kiện xếp hạng và có control cùng thiết bị |
| R1 | Tái lập SuperADD và so với v5 mask | Dùng code/bank chính thức, dữ liệu public cùng SHA; mọi khác biệt cấu hình ghi rõ | Xác định khoảng cách baseline; không trộn checkpoint hoặc precision |
| R2 | Pilot feature reconstruction + residual head | `fruit_jelly`, `vial`, seed 0; reference và một head tiết kiệm; smoke 15 phút, pilot tối đa 60 phút/cấu hình trước dự toán lại | Runtime/VRAM đạt, synthetic holdout không sụp; giữ được mask thật khi đánh giá |
| R3 | Pilot native CNN | `can`, `sheet_metal`, seed 0; stride 4/8, tile 768 | Có tín hiệu lỗi nhỏ tốt hơn và không chỉ tăng FP phản xạ |
| R4 | Screen ứng viên cố định | Bốn category trong kế hoạch M00; thêm `can` là diagnostic bắt buộc cho nhánh fine | Chọn tối đa một ứng viên mask; CNN5 giữ là đối chứng map |
| R5 | Kiểm tra đủ tám category | Cùng control/candidate, seeds 0/1/2 nếu dự toán đủ; đánh giá cả regular/shift/all | Gain macro bền, không đổi cấu hình theo category |
| R6 | Chuẩn bị candidate xuất | Kiểm tra PNG/TIFF native, float16, kiểm tra đầy đủ file và receipt; đo runtime | Recipe và protocol khóa trước một lần đánh giá server được phép |

R4 trên public là **development**, vì public đã dùng nhiều lần. Nếu bảng đích áp dụng quy tắc
VAND 4.0, chỉ chọn cấu hình bằng normal/synthetic holdout và dùng public để báo cáo sau khi khóa;
không dùng R4 để chọn lại. Các quy tắc công bố cấm tối ưu hyperparameter trên test_public và
cấm chọn expert theo category. [FAQ kỹ thuật](https://sites.google.com/view/vand4-cvpr2026/challenge).
Nhánh v6 lịch sử đã chọn hậu xử lý trên public; không gán lại tư cách competition-compliant
cho kết quả cũ. Bảng server đang mở và cuộc thi đã kết thúc là hai đích khác nhau.

Ngưỡng thực dụng cho screen development kế thừa kế hoạch cũ: macro SegF1 tăng ít nhất 0.01,
AU-PRO giảm không quá 0.01, không category nào giảm quá 0.05. Trước R5 khóa ứng viên, yêu cầu
gain SegF1 ít nhất 0.02 ở mean ba seed, guard AU-PRO −0.01 và per-category −0.03. Báo bootstrap
paired 10k lần theo object, giữ các capture cùng nhau; CI không bao gồm 0 cho gain chính.
Các so sánh xác nhận cuối cần khai báo family và điều chỉnh Holm. Không dùng một pilot seed 0
làm bằng chứng đã đạt các điều kiện này.

Nếu chỉ AU-PRO tăng và mask không đổi, ghi nhận ứng viên map; không gọi đó là thành công của
mục tiêu SegF1. Nếu chưa đạt, giữ v6 và công bố kết quả âm thay vì quét tiếp private leaderboard.
Vòng trước của dự án tự giới hạn hai submission; nghiên cứu này không tự nộp thêm hay tạo
tài khoản benchmark khác để lấy thêm lượt.

## 6 Ngân sách và cách dùng năm workspace

Theo giá công khai ngày đối chiếu, chi phí GPU cộng **4 CPU core và 16 GiB RAM** xấp xỉ:

| GPU | USD mỗi giờ tổng |
|---|---:|
| A10 | 1.31 |
| L40S | 2.31 |
| A100 40 GB | 2.51 |
| A100 80 GB | 3.01 |
| H100 | 4.61 |

Đây là giá tài nguyên, chưa gồm storage/egress/startup. Phải hỏi lại billing API trước job;
dùng thời gian pilot để dự toán USD/job. A10 là mốc đã đo của repo. Với head/decoder lớn, thử
L40S khi cần RAM hoặc khi đo được chi phí mỗi job thấp hơn; trên thiết bị mới chạy lại matched
control. [Giá Modal](https://modal.com/pricing).

Khi thực thi R1/R2, SDK trả A10 **1.10 USD/GPU-giờ**, CPU **0.04730 USD/core-giờ** và
RAM **0.008 USD/GiB-giờ**. Vì vậy worker 4 core + 16 GiB là **1.4172 USD/giờ**;
4 core + 32 GiB là **1.5452 USD/giờ**. Các reservation thực tế dùng giá SDK này thay cho
bảng ước tính phía trên; xem [receipt giá và billing](../reports/studies/modal/round2/billing-account-1.json).

Ledger hiện tạm giữ khoảng **7.64 USD ở workspace 1**, không phải hóa đơn hoặc số dư credit.
Phân bổ đề xuất thay cho phần tương lai của kế hoạch cũ:

| Workspace | Trần mới | Vai trò |
|---|---:|---|
| 1 | 16 USD | Đối chứng SuperADD/v5, calibration, cache/artifact dùng chung trong workspace |
| 2 | 24 USD | INP reconstruction và residual decoder; pilot rồi screen |
| 3 | 24 USD | Native CNN, synthetic và kiểm tra chi tiết nhỏ |
| 4 | 24 USD | PCA cục bộ tối đa 8 USD, phần còn lại cho matched controls và ứng viên thắng |
| 5 | 24 USD | Xác nhận đa seed tối đa 16 USD, export/tính chi phí và phần phát sinh |

Trần job mới **112 USD**; cộng ledger cũ vẫn dưới 125 USD phần chính. Còn khoảng **30.36 USD**
chưa phân bổ, bao gồm 25 USD dự phòng ban đầu. Đây là phương án theo pool 150 USD đã biết;
chưa đối chiếu số dư hiện tại hoặc tài nguyên mới ngoài năm workspace. Không cần dùng hết quỹ.

Mỗi workspace tải trực tiếp data/checkpoint và kiểm SHA. Các volume và GPU không tự trở thành
một cụm DDP xuyên năm tài khoản; dùng chúng cho các job độc lập. Chỉ chuyển artifact cần thiết
và metadata; không upload lại toàn bộ feature cache qua máy người dùng.

Backbone đóng băng nhưng cache feature đầy đủ vẫn có thể rất lớn: bốn tầng × 40×40 token ×
1280 chiều × float16 khoảng **15.6 MiB/tile**, trước metadata; tám tầng gấp đôi. Một nghìn tile
đã khoảng 15.3 GiB cho bốn tầng, chưa có synthetic. Cache normal theo shard, sinh synthetic
online hoặc cache subset hữu hạn. PCA/projection giảm chiều là một thay đổi mô hình cần ghi
và đối chứng; projection học được thì không dùng cache đã chiếu từ một checkpoint cũ.

## 7 Các thay đổi kỹ thuật cần làm khi mở vòng thực thi

| Thành phần dự kiến | Trách nhiệm |
|---|---|
| `src/inspector/models/feature_reconstruction.py` | Adapter INP/Dinomaly; xuất encoder/decoder feature, residual và receipt |
| `src/inspector/models/native_patchcore.py` | CNN tile native, stride nông, streaming bank, ghép biên |
| `src/inspector/models/residual_mask_head.py` | Decoder nhiều kênh, loss phân vùng, lưu checkpoint không pickle |
| `src/inspector/data/synthetic_defects_v3.py` | Generator mới có version riêng; không thay đổi stable-v2 |
| `scripts/modal_research_round2.py` | Job theo workspace, budget/timeout, checkpoint, thu metadata, resume |
| Config và run manifest mới | Data/fold SHA, checkpoint, preprocessing, precision, GPU, nguồn external và metric |

Đây là danh sách cần triển khai, các file trên chưa được tạo trong đợt nghiên cứu này.
Workers hiện có nhiều chỗ gắn account 1; controller mới phải nhận account rõ ràng và ghi ledger
đúng workspace, đồng thời kiểm cả trần nhánh lẫn trần tài khoản.

`modal_baseline.remote_paths` hiện đưa hash toàn bộ `src` vào identity. Thêm model mới có thể
làm đường dẫn cache cũ đổi dù model cũ không đổi. Vòng mới cần artifact resolver theo receipt
đã lưu, kiểm hash những thành phần tác động đến feature và schema cache; không vô tình refit
toàn bộ baseline vì thêm một module không liên quan. Cache M02/M03 cũ giữ nguyên provenance.

Đối chiếu reference cần kiểm thêm bốn khác biệt có thể ảnh hưởng điểm: weights Meta và timm,
brightness trước/sau normalization, cách giữ token ở biên tile, và ngưỡng tính từ normal holdout.
Code hiện nhân brightness trên RGB rồi clip trước normalization; paper SuperADD mô tả nhân
sau normalization. Audit code công bố ở commit `44cf251` trong R1 đã xác nhận tác giả cũng
nhân/clip trên RGB trước normalization, giống repo. Vì vậy code không ủng hộ giả thuyết khác
biệt này; kết quả và những khác biệt thực tế được theo dõi trong
[báo cáo vòng R1/R2](../reports/18-modal-reference-and-residual-pilot.md).

Thứ tự ưu tiên thực thi là **R0/R1 → residual decoder → native CNN → ghép một ứng viên → R5**.
PCA có quota nhỏ và có thể dừng sớm. Chưa ưu tiên backbone 7B, full fine-tuning, diffusion
sinh ảnh hoặc ensemble nhiều model: các phép thử đó chỉ có cơ sở sau khi residual decoder,
chi tiết native và calibration đã được đo với control phù hợp.

Các phép tính nguồn được lưu ở
[evidence.json](../reports/studies/architecture-review-20261202/evidence.json).

## 8 Bài học từ pilot thực thi, cập nhật 03/12/2026

R2 đã chạy hai cấu hình nén feature xuống 128 chiều trên `fruit_jelly` và `vial`, rồi kiểm tra
lại cả hai bằng trọng số đã lưu và tile đúng 16×16 token như lúc train. Tám phép replay trên
normal validation trùng byte float16; không có bước huấn luyện bổ sung. Kết quả chi tiết nằm
trong [báo cáo 18](../reports/18-modal-reference-and-residual-pilot.md).

- **Khóa ngữ cảnh train/inference ngay trong protocol.** Prototype attention và GroupNorm phụ
  thuộc kích thước miền không gian. Đổi từ crop sang toàn lưới đã làm kết quả thay đổi mạnh;
  pilot tiếp theo phải có kiểm tra replay và hình học tile trước khi chấm test.
- **Đo riêng tác động của nén và ghép tầng.** Shared projection là ablation có khai báo sau kết
  quả đầu tiên, chưa chứng minh một cách ghép luôn tốt hơn. Không coi bản nén, lấy trung bình
  các tầng và dùng subset 96 normal là phép tái lập INP/ISVL++ đầy đủ. Giữ nhánh theo tầng hoặc
  đối chứng với feature nhiều chiều hơn trước khi tăng độ sâu decoder.
- **Đánh giá chuyển ngưỡng từ synthetic riêng với khả năng xếp hạng pixel.** Ngữ cảnh đúng giúp
  AU-PRO ở một số trường hợp nhưng mask tại ngưỡng synthetic đã khóa vẫn kém đối chứng. Không
  tiếp tục quét thêm hai cấu hình nén này trên public; phép calibration mới phải khóa bằng
  normal/synthetic holdout trước khi đọc kết quả public.

Pilot CNN ở độ phân giải gốc đã hoàn tất trên workspace 3, xem
[báo cáo 20](../reports/20-native-cnn-pilot.md). Hai category dùng cùng 64 normal, bank 10k,
layer2 và sigma 4 pixel native. AU-PRO tăng 0.5399 → 0.6207 nhưng SegF1 giảm 0.5587 → 0.5134;
ClassF1 cũng giảm. Pilot thất bại, không thay v6. Ở wallplugs shift, false-positive pixel tăng
802.103 → 1.467.640 dù false-negative giảm, cho thấy cần đo riêng calibration dưới thay đổi
capture. Đây là diễn giải development, chưa chứng minh quy tắc threshold thay thế.

Phép thử tiếp theo nên so continuous map native với đúng nhánh LR2/v6 trong khi giữ mask v6
cố định; cải thiện trước đối chứng CNN subset không chứng minh thắng LR2. Nhánh calibration
mask phải khóa bằng normal/synthetic holdout trước khi chấm public. Reconstruction đầy đủ vẫn
chưa có số đo. Resolver R1 đã đọc đúng cache theo hash worker lịch sử và xác minh receipt; nó vẫn yêu cầu
toàn bộ implementation `src` khớp, chưa thay thế bằng cơ chế hash phụ thuộc theo từng module.
