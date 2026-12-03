# Giải pháp cải thiện mask sau pilot native CNN

Ngày cập nhật: **03/12/2026**, Asia/Saigon.

Các phép thử morphology và decoder residual đã chạy. Morphology không đạt gain gate;
pilot decoder hoàn tất 6 head × 1.000 bước nhưng không có cặp scalar/vector nào cùng vượt
hiệu chuẩn normal. Ưu tiên cho decoder tiếp theo là **phủ đủ cửa sổ normal**, rồi đo riêng
độ mịn mask và cơ chế chọn expert bằng calibration. Với mục tiêu AU-PRO, pilot PCA đã
qua gate so với KNN cùng bank nhưng chưa vượt anchor có CNN. Nhánh native CNN có giá trị làm tín hiệu chi tiết, nhưng
phép max-fusion cùng mask rule cũ đã thất bại.

Đích kỹ thuật là SegF1 trên đủ tám category, đồng thời kiểm soát ClassF1 và ảnh shift.
VAND 4.0 xếp hạng Industrial Track theo thứ hạng SegF1 của hai tập private.
[Quy tắc chính thức, mục 3.3](https://arxiv.org/html/2610.04392v1).
Theo trao đổi tiếp theo, bảng cần đối chiếu là **MVTec AD 2 Benchmark**, nơi đã nộp v6/S2.
Snapshot công khai 03/12/2026 có 1.093 kết quả: top 100 SegF1 private cần **54,87** so với v6
**53,76**, còn AU-PRO private cần **77,25** so với **62,97**. Bảng chung mặc định sắp AU-PRO;
đây là mục tiêu khác với xếp hạng challenge theo SegF1. Xem
[báo cáo 24 và snapshot có SHA](../reports/24-mvtec-leaderboard-targets.md).
Do đó, lượt mask đang đăng ký vẫn chạy nguyên protocol; nhánh AU-PRO cần đối chứng map trực
tiếp với LR2/v6 và một kiến trúc map mạnh hơn. Không quy pilot public thành thứ hạng private.

## Bằng chứng mới quyết định hướng nghiên cứu

Chẩn đoán dùng các mask đã kiểm SHA/count ở pilot, ground truth public đúng manifest và
script [modal_mask_failure_analysis.py](../scripts/modal_mask_failure_analysis.py).
Các phép dùng ground truth dưới đây chỉ phân tích nguyên nhân, không phải điểm của model mới.

| Phát hiện | Số đo | Hệ quả |
|---|---|---|
| Báo nhầm trên sheet_metal nằm trong chính ảnh có lỗi | Native: 99,95% FP pixel ở ảnh anomalous | Bộ lọc loại ảnh normal không giải quyết được SegF1 của nhóm này |
| Wallplugs không chỉ bị lệch biên | 94,02% FP pixel trên ảnh anomalous của native cách lỗi thật hơn 64 pixel | Cần phân biệt vùng normal với lỗi trong ảnh; chỉ làm mượt hoặc sửa đường biên là chưa đủ |
| Image gate lý tưởng vẫn không bắt kịp anchor | Giả sử biết đúng mọi ảnh normal, native macro SegF1 hai nhóm chỉ đạt 0,5747, so với M02 full-bank 0,6468 | Đây là upper bound của thao tác xóa riêng mask ảnh normal khi giữ nguyên mask ảnh lỗi; không tiếp tục ưu tiên image gate đơn thuần |
| Can bị ảnh hưởng mạnh bởi erosion | Score lý tưởng bằng GT: rule v5 đạt F1 0,2894; cùng rule bỏ erosion đạt 0,7867 | Cần bảo vệ vùng mảnh trước khi tăng độ lớn backbone |
| Lưới 1/4 chưa giải thích việc can gần zero | Oracle chọn ô 1/4 tùy ý đạt tối đa F1 0,7885 | Có mất mát lượng tử hóa, nhưng còn khoảng cách lớn ở feature, threshold và hậu xử lý |

Phép replay `can` đặt score bằng mask GT nhị phân, tau cố định 0,5 rồi chạy cùng quy tắc trên
90 ảnh lỗi. Rule hiện tại chỉ giữ 17,0% pixel lỗi. Khi bỏ erosion, số TP tăng 2.610 → 12.570,
nhưng FP cũng tăng 78 → 4.038. Đây không phải bằng chứng bỏ erosion sẽ cải thiện model thật:
map thật có nhiễu và có thể chưa vượt threshold ở vị trí lỗi. Nghiên cứu E21b trước đây cũng đã
thử nhiều biến thể morphology trên map thật và chỉ thay đổi macro khoảng 0,01.

## Phép thử đầu tiên bảo vệ component bị erosion xóa hết

Ứng viên đầu giữ toàn bộ phép tính v5, chỉ thay một bước: erosion từng connected component;
nếu một component bị xóa hoàn toàn thì trả lại component trước erosion. Những component còn
sống vẫn chịu erosion như cũ. Không dùng category hay GT trong hàm dự đoán, không chọn lại
threshold và không đổi radius.

Prototype nằm ở [modal_component_preserving_mask.py](../scripts/modal_component_preserving_mask.py),
đã kiểm tra trường hợp vùng mảnh, vùng lớn, ảnh rỗng, image mark và các bất biến của v5.
Với tau dương, `min_area=0`, `mark=0.9`, mask chỉ có thể mở rộng và quyết định ảnh được giữ
nguyên. TP không giảm, nhưng FP có thể tăng; đó là lý do phải có gate normal-pixel FPR.

Trước public, chạy trên normal validation thật và fixture hình mảnh để kiểm tra cơ chế.
Dừng nếu pixel FPR tăng quá 0,00001. Sau đó chỉ chấm **một policy chung trên cả tám nhóm**,
giữ continuous-map files giống byte với đối chứng. Yêu cầu macro SegF1 tăng ít nhất 0,01,
không nhóm nào giảm quá 0,03 và cận dưới CI paired theo vật thể lớn hơn zero. Không giữ riêng
nhóm thắng. Trần **0,60 USD**, CPU trên workspace 1.

Đã thực thi: [báo cáo 22](../reports/22-mask-improvement-experiments.md). Cả tám normal gate
đều pass, nhưng macro SegF1 public 0,609422 → 0,609411; ClassF1 giữ nguyên và map giống byte. Ứng viên
không đạt gate và đã dừng. Lợi ích của replay score GT không chuyển sang map model thật:
chỉ thêm 80 TP nhưng thêm 2.192 FP pixel trên 1.084 ảnh. Không tiếp tục sweep policy này.

## Kiến trúc chính decoder từ retrieval residual

Thay vì cho head xem bốn khoảng cách DINO và một khoảng cách CNN, giữ vector chênh lệch của
từng patch với normal gần nhất. Với từng block:

`j = argmin ||q - bank[j]||`, sau đó `R = abs(q - bank[j])` và thêm cosine distance.

Thực hiện NN trong đủ **1.280 chiều của H+**; chỉ chiếu giảm kênh bằng lớp 1×1 học được sau
khi đã tạo residual. Mỗi block có projection riêng, không lấy trung bình các hệ tọa độ đã
random-project độc lập. Prototype R2 đã nén về 128 chiều trước tái dựng nên không kiểm tra
giả thuyết này.

```mermaid
flowchart TD
    I[Tile native 1024 x 1024 phủ kín ảnh] --> D[DINOv3 H+ đóng băng]
    D --> N[NN đủ 1280 chiều từng block]
    B[Bank normal có ID nguồn] --> N
    N --> R[Vector residual và cosine từng block]
    R --> P[Projection học được riêng từng block]
    I --> C[WRN nông và RGB giữ chi tiết]
    P --> H[Decoder phân vùng nhẹ]
    C --> H
    H --> M[Mask stride 2 hoặc mịn hơn]
    M --> T[Threshold khóa bằng holdout normal và synthetic]
```

Nhánh WRN/RGB giúp định vị lỗi nhỏ; không dùng DINO làm hard gate để cắt ROI, vì `can` có thể
không tạo proposal. Decoder dưới 2 triệu tham số, cùng cấu trúc và hyperparameter cho mọi
category. Từng category có bank riêng. Training và inference dùng cùng tile, padding và
ngữ cảnh normalization, tránh lỗi crop/full-grid đã gặp ở R2.

ISVL++ cung cấp ví dụ trực tiếp về residual từng kênh cộng cosine và decoder upsample.
Thiết kế ở đây thay encoder–decoder tái dựng bằng retrieval normal, nên là giả thuyết riêng
cần đo. [Mã ISVL++ đã pin](https://github.com/ISVL119/isvl-plusplus/blob/ba197c84a09b7acba4a47f0a6f5a424d6a05a6eb/models/uad2.py).
RAD hỗ trợ hướng nghiên cứu retrieval nhiều tầng; các benchmark tác giả nêu không gồm AD 2,
nên không dùng kết quả RAD để dự báo SegF1 của dự án.
[RAD, ICML 2026](https://proceedings.mlr.press/v306/zhang26ck.html).

### Đối chứng và phân chia dữ liệu

Pilot gồm `can`, `sheet_metal`, `wallplugs`, seed 0. Chọn 96 normal theo hash ID, chia cố định
48 ảnh chỉ fit bank, 32 ảnh chỉ train head và 16 ảnh chỉ holdout. Mọi crop, synthetic và phiên
bản đổi sáng của một ảnh nằm cùng vai trò. Bank dùng cho train head và test là cùng bank
48 ảnh; không refit bank bằng ảnh holdout sau khi chọn threshold. Cách này tránh self-match
và thay đổi phân phối do đổi kích thước bank giữa calibration với inference.

Đối chứng scalar dùng L2/cosine của cùng lần retrieval; ứng viên dùng residual vector.
Cả hai dùng cùng decoder phần sau, nhánh chi tiết, crop sequence, augmentation và lịch tối ưu.
Số tham số projection đầu vào khác nhau, cần báo riêng. M02 full-bank là anchor thứ hai:
thắng scalar subset nhưng chưa vượt anchor không đủ để mở rộng.

M02 banks cũ không có ID nguồn cho từng hàng DINO nên không thể giả định chúng cho phép loại
đúng ảnh nguồn khi train head. Bank pilot phải ghi provenance đó từ lúc fit. Cache distance
map M03 cũng không thể khôi phục residual vector; cần cache mới có identity riêng. Giữ nguyên
`src/`, recipe v6 và đường dẫn bank lịch sử; đặt adapter trong nhánh nghiên cứu trước.

### Huấn luyện và hiệu chuẩn

Khởi đầu tối đa 1.000 bước, batch 1, BCE có trọng số giới hạn cộng Dice. Chọn checkpoint theo
loss trên holdout ảnh gốc, không dùng public. Dùng cùng augmentation sáng có biên độ chặn
cho scalar và vector; không đổi preprocessing ảnh thật sang flat-field hoặc chuẩn hóa exposure
đã thất bại. Giữ một họ synthetic ngoài training để đo chuyển giao.

Threshold chọn trong grid 0,05–0,95, bước 0,05, bằng F1 thấp nhất giữa các họ synthetic
holdout, dưới ràng buộc FPR empirical trên normal. Không có threshold thỏa điều kiện thì
dừng, không nới ràng buộc theo kết quả public. Bộ normal nhỏ không tạo bảo đảm FPR ảnh 1%
khi đổi capture.

Trước GPU training, cần hoàn thiện worker, generator holdout, lịch optimizer và manifest
cache rồi commit cấu hình thực thi. Smoke normal phải đo VRAM, bytes/crop, replay NN-distance,
căn chỉnh residual/RGB và phủ tile. Dùng số đo đó để quyết định có đủ trần 8 USD cho ba nhóm.
Phần indexed NN và decoder đã có worker smoke chạy thật trên A10 ở cả ba nhóm: RMS replay
bằng 0 trên 12 trường hợp, head vector 580.097 tham số, peak khoảng 2,425 GiB và output
512×512 cho tile 1024. Smoke chỉ dùng sáu ảnh train normal. Lượt tiếp theo đã hoàn tất bank
10k và cache 224 record cho mỗi nhóm, rồi train 1.000 bước/head: can chỉ scalar pass,
wallplugs chỉ vector pass, sheet_metal cả hai fail. Protocol yêu cầu cả hai cùng pass nên
**không mở public feature của head ở cả ba nhóm**. Xem đầy đủ loss, threshold và gate trong
[báo cáo 23](../reports/23-trained-vector-residual-pilot.md).

## Các đối chứng phụ và hướng chưa ưu tiên

- **Full-dimensional ISVL++**: ưu tiên checkpoint do tác giả cung cấp làm đối chứng, với đúng
  code và threshold đi kèm. Bản nén R2 không đại diện cho bản đầy đủ. Hướng này có thêm DTD và
  anomaly bank, vì vậy báo riêng khác biệt dữ liệu. Tác giả ghi nhận threshold khác nhau giữa
  GPU; không dùng threshold công bố cho head tự train.
  [Hướng dẫn tác giả](https://github.com/ISVL119/isvl-plusplus).
- **MEBin**: một đối chứng CPU có thể thử sau. Cơ chế tìm khoảng ổn định của connected
  components khác threshold cố định, nhưng README dùng extrema trên toàn bộ ảnh đầu vào.
  Nếu áp dụng trong protocol này, phải khóa range từ normal calibration, kiểm batch-invariance
  và tắt GT cropping. Đó là adaptation có khai báo, không gọi là tái lập nguyên bản.
  [MEBin chính thức](https://github.com/HUST-SLOW/MEBin).
- **Native continuous map so với LR2/v6**: giữ một phép so rẻ để đánh giá AU-PRO, nhưng map
  tốt hơn với mask không đổi không được tính là thành công của hướng SegF1.

Chưa ưu tiên thêm backbone lớn, SAM cho mọi ảnh, hoặc quét lại global gain. FP xa lỗi ở
wallplugs đòi hỏi thông tin phân biệt vùng; sửa biên đơn thuần không xử lý nguyên nhân đó.

Với mục tiêu top 100 theo AU-PRO mặc định, bổ sung nhánh **normal-subspace PCA** trước khi
nâng backbone. SubspaceAD fit PCA trên feature normal rồi đo sai số tái dựng ngoài subspace;
không cần train head synthetic. Mã RIIPS dùng DINOv3 7B native, hai block cuối, EV 0,99 và
mean aggregation; setup kiểm chứng của tác giả là RAM 64 GiB, GPU 46 GiB trở lên, không phải
minimum đã chứng minh. Thử nguyên lý PCA trên H+ hiện có là adaptation riêng, không gọi là
tái lập submission 7B. Source đã xác định:
`riips/VAND4.0_IndustrialTrack_Regular@a45c1481d6679d5e59266a99cecf615bd006b101` và
`CLendering/SubspaceAD@ef56d5c8ab2f1feb7dda1c93b25cc3f73f0960d7`.
[Code RIIPS](https://github.com/riips/VAND4.0_IndustrialTrack_Regular),
[bài báo SubspaceAD](https://arxiv.org/abs/2602.23013).

Pilot map nên giữ cùng encoder/crop/normal IDs giữa KNN và PCA, EV cố định 0,99, không chọn
rank theo public. So với LR2/v6 thật trước khi đề xuất thay map; giữ mask khi đo riêng AU-PRO.
Nếu tái sử dụng bank density-selected 10k thay vì toàn bộ normal tokens, phải báo khác biệt
fit distribution đó. Bản tác giả dùng tích lũy mean/covariance và eigendecomposition float64,
sau đó score là tổng bình phương residual tái dựng. Cần kiểm parity trước khi dùng float32 hay
đồng nhất các shortcut năng lượng với cách tính residual trực tiếp. Không mở 7B chỉ vì còn credit.

## Phép thử cụ thể sau lượt train scalar và vector

Pipeline đã được hiện thực trong `modal_vector_fit.py` với cấu hình
`vector-residual-fit-v1.json`: bank 10k mỗi block, 224 record/cache/category, 1.000 bước
mỗi head và gate normal/synthetic trước public. Protocol được commit `83cf6f6`, worker
`0a11158`. Kết quả, kể cả trường hợp dừng ở hiệu chuẩn, nằm trong
[báo cáo 23](../reports/23-trained-vector-residual-pilot.md).

Kiểm tra CPU trên đúng crop và normal gốc của lượt train tái tạo **384** mẫu lỗi tổng hợp,
không mở ảnh public. Trong nhãn stable-v2 của tập train, pixel hoàn toàn không đổi chiếm
4,81% ở can, 1,71% ở sheet_metal và 3,76% ở wallplugs. Tỷ lệ pixel có max RGB delta dưới
8/255 tương ứng là 5,53%, 22,37% và 40,71%. Đây là chẩn đoán tín hiệu/nhãn, chưa chứng minh
nguyên nhân của lỗi model. Không sửa generator giữa lượt train đang chạy.

| Thay đổi | Cách thực hiện có thể kiểm chứng | Điều kiện ưu tiên |
|---|---|---|
| Nhãn synthetic theo thay đổi thật | Nhãn dương phải nằm trong pixel thực sự đổi; thống kê riêng các dải contrast yếu/vừa/mạnh và độ rộng 1–6 px. Giữ nhánh lỗi yếu để đo, tránh biến mọi lỗi thành mảng màu dễ nhận | Khi head không vượt gate synthetic hoặc nhãn hiện tại gây nhiễu |
| Decoder stride 1 | Giữ nguyên DINO/bank/NN/cache; đưa lớp fine RGB từ 512 lên 1024 và train trên nhãn native. Số tham số có thể giữ nguyên, nhưng phải đo lại VRAM/runtime và hiệu chuẩn mới | Khi head đã học được vùng lỗi nhưng mất vùng mảnh; không kỳ vọng sửa FP xa lỗi chỉ bằng tăng độ mịn |
| Scalar có dung lượng tương đương | Mỗi projection thay `2→64` bằng `2→1224→64` với ReLU ở giữa; tổng 580.193 tham số so với vector 580.097. Giữ dữ liệu/lịch train và decoder chung | Nếu vector vượt scalar, dùng phép này kiểm tra lợi ích thông tin residual so với dung lượng; thêm tầng cũng thay đổi lớp hàm nên vẫn báo giới hạn của đối chứng |
| Kết hợp lỗi ở feature và ảnh | So sánh image-synthesis hiện tại với cùng nhánh cộng nhiễu feature có gradient ascent và phép chiếu bị chặn. Chỉ fit tâm/radius trên train normal; encoder đóng băng | Khi detector học tốt synthetic ảnh nhưng chuyển giao kém; là adaptation của GLASS, cần đối chứng riêng |
| Checkpoint ISVL++ đầy đủ | Dùng weights, preprocessing và threshold cùng phiên bản tác giả; báo riêng DTD/anomaly bank và hậu xử lý | Đối chứng kiến trúc đầy đủ nếu retrieval decoder không đạt; không suy ra từ bản R2 nén |

GLASS kết hợp tổng hợp ở feature và ảnh, với gradient ascent và ràng buộc chiếu;
đó là cơ sở cho giả thuyết về phạm vi lỗi tổng hợp, không phải bằng chứng tăng điểm AD 2.
[Bài báo gốc](https://arxiv.org/abs/2407.09359),
[mã tác giả](https://github.com/cqylunlun/GLASS).

Trong lượt hiện tại, ring không đi vào optimizer nhưng tham gia chọn checkpoint và threshold,
vì vậy không gọi ring là phép kiểm định độc lập. Lượt tiếp theo nên tách 16 holdout original
thành 8 để chọn checkpoint và 8 để hiệu chuẩn; khóa weights và threshold trước khi đo thêm
một họ lỗi thứ ba. Họ thứ ba chỉ là phép đo chuyển giao sau khóa, không dùng để chọn lại tau.
Normal validation thật vẫn được dùng đúng vai trò hiệu chuẩn. Báo FPR empirical cùng cỡ mẫu;
không diễn giải vài chục normal thành bảo đảm FPR quần thể 1%.

Chẩn đoán normal-only sau kết quả can đã khóa weights và thử đúng 16 original holdout trên
toàn ảnh. Ở mức 0,95 dùng riêng cho chẩn đoán, vector báo nhầm **1/16 crop → 4/16 toàn ảnh**,
scalar **0/16 → 0/16**. Các pixel thuộc cùng context/ownership khớp xác suất tuyệt đối.
Do đó cần đưa **mọi cửa sổ normal gốc** vào mục tiêu normal hoặc lấy mẫu phủ vị trí qua epoch,
thay vì chỉ một crop cố định cho phần normal. Giữ synthetic theo original để tránh rò dữ liệu.
Đối chứng đầu nên giữ bank, channel statistics và lịch chọn original/kind hiện tại: 40% bước
normal/gain, 60% synthetic. Chỉ ở bước normal/gain mới chọn thêm cửa sổ theo hash của
original và bước; không tăng tỷ lệ normal chỉ vì có thêm cửa sổ. Như vậy có thể kiểm tra riêng
phạm vi ảnh trước khi gộp hard-negative mining hay thay loss. Hai arm phải hiệu chuẩn trên
full-frame holdout normal và true validation với cùng ràng buộc.
Phạm vi ảnh giải thích một phần false alarm; con số validation 19/46 ở vector còn đòi hỏi kiểm
tra khái quát giữa original, không đủ cơ sở gọi đó là hiệu ứng ánh sáng. Phép probe không chọn
threshold mới và không mở public. Protocol chẩn đoán: `vector-normal-coverage-audit-v1.json`.

Để giảm chi phí, các ablation head có thể tái sử dụng cache residual hiện tại sau kiểm SHA,
vì thay stride/loss/head không cần tính lại DINO. Cache key cho phiên bản sau nên phụ thuộc
đúng encoder, bank, crop và generator; thay report/evaluator không nên buộc tính lại feature.
Preload cache train vào RAM hoặc chuyển sang shard không nén cần được đo và kiểm parity
trước khi thay LRU nhỏ. Đây là tối ưu triển khai; không tính thành cải thiện độ chính xác.

Mỗi lượt mới cần khóa một phép so sánh và trần chi phí từ runtime đã đo. Chỉ mở full tám nhóm
sau khi vượt cả scalar và anchor; không lấy riêng category thắng để thay mask sản xuất.

## Thứ tự công việc và ngân sách đề xuất

### Kết luận sau PCA và phép ghép với CNN

[R5](../reports/25-subspace-map-pilot.md) vượt KNN cùng bank: macro AU-PRO ba nhóm
0,0949 → 0,2906, nhưng vẫn dưới M02 fused context 0,4109. [R6](../reports/26-pca-native-cnn-fusion.md)
replay đúng cả hai đối chứng R3 rồi thay nguồn DINO bằng PCA trong max-fusion với CNN native.
Macro hai nhóm giảm **0,6207 → 0,4693**; shift giảm 0,6162 → 0,4564. Dừng policy này, không
giữ riêng sheet_metal regular hoặc quét tiếp hệ số theo public. Vì R6 vừa bỏ nguồn DINO cũ
vừa thêm PCA, kết quả chưa tách được mất tín hiệu DINO khỏi tác động của đuôi điểm PCA.

Các bước tiếp theo đáng ưu tiên:

1. **Map native và đối chứng đầy đủ.** Nhánh R3 CNN+DINO vẫn tốt nhất trong phép so trực tiếp
   vừa replay. Tách câu hỏi continuous-map khỏi mask, khôi phục cache LR2/v6 gốc hoặc đăng ký
   một control mới có tên riêng. Kiểm đủ tám nhóm trước khi nâng thành ứng viên sản xuất.
2. **Reference 7B hoặc ISVL++ đúng cấu hình tác giả.** PCA trên H+ tiled/bank 10k không đại diện
   cho DINOv3 7B native/all-normal-token. Trước GPU lớn, kiểm quyền tải và SHA checkpoint trên CPU,
   pin source/image rồi profile normal lớn nhất với trần nhỏ; giữ hai block cuối và EV 0,99 cho
   reference PCA. Chỉ mở public khi fit RAM/VRAM/runtime. Các workspace chia job độc lập, không
   ghép VRAM cho một model.
3. **Normal phủ toàn ảnh trước khi train lại head.** Giữ tỷ lệ 40/60 bước như thiết kế phía trên;
   thử coverage riêng trước stride 1 hoặc tăng capacity. Một router expert có thể chọn head theo
   gate normal/synthetic và fallback theo cùng luật cho mọi category, nhưng cần calibration tách
   biệt. Không lấy lựa chọn từ category thắng trên public.
4. **Chẩn đoán fusion trước khi học thêm tham số.** Đo CNN-alone và vùng DINO/PCA chi phối để
   tách mất cue với thêm FP. Nếu học fusion ba nguồn, phải có cache cross-fit theo original cho
   cả ba backbone/bank; tránh train trên normal đã tự xuất hiện trong bank. Hiệu chuẩn cả đuôi
   điểm normal thay vì giả định P95 làm các nguồn tương đương ở vùng FPR thấp. Khóa phép thử mới
   trước khi xem điểm; đây là giả thuyết tiếp theo, chưa phải cải thiện đã xác nhận.

| Workspace | Công việc | Trần mới đề xuất | Điều kiện trước bước sau |
|---|---|---:|---|
| 1 | Component-preserving erosion trên cache cố định | 0,60 USD | Đã chạy và dừng do không đạt screen; tổng cap round 2 thành 15,7/16 USD |
| 3 | Smoke rồi pilot scalar/vector residual trên ba nhóm | 8 USD | Vượt cả scalar control và anchor ít nhất 0,015 macro SegF1; không nhóm giảm quá 0,03; regular/shift không giảm |
| 3 | Pilot map PCA EV 0,99 so với KNN trên cùng bank H+ | 2,40 USD | Protocol riêng `c907a28`; tăng macro AU-PRO ít nhất 0,03, worst category không dưới −0,03, regular/shift không giảm; sau đó mới so LR2/v6 thật |
| 3 | Ghép PCA với CNN native đã fit | 0,60 USD | Replay R3 trước khi mở map ứng viên; một policy max-fusion cố định, không train hoặc chọn lại tau |
| 2 | Đối chứng checkpoint ISVL++ đầy đủ | 6 USD | Pin code/weights/threshold, normal parity và dự toán trước inference; cap cộng dồn 19,5/24 USD |
| 4 | Đánh giá đủ tám nhóm cho một ứng viên mask đạt pilot | 6 USD | Tính lại dự toán từ runtime pilot; khóa cùng policy trước chạy |
| 5 | Dự phòng refinement hoặc một seed lặp lại | 4 USD | Chỉ mở khi có ứng viên vượt gate, không chạy sweep diện rộng |

Tổng envelope mới đề xuất sau khi bổ sung PCA và fusion là **27,60 USD**. Phần CPU 0,60 USD và smoke
0,80 USD thuộc trần vector 8 USD đã được mở trong báo cáo 22. Phần train 7,20 USD còn lại
được mở ở báo cáo 23; PCA có trần riêng 2,40 USD ở báo cáo 25. Tổng cap native trước đó 4 USD,
vector 8 USD, PCA 2,40 USD và fusion 0,60 USD trên workspace 3 là **15,00/24 USD**. Đối chứng ISVL++ đầy đủ,
full tám nhóm cho ứng viên mới và reserve trên workspace khác vẫn chưa khởi chạy. Compute,
reservation và SDK metering được ghi riêng trong từng báo cáo; chúng không phải hóa đơn.
Workspace 3 đã có data của hai nhóm pilot và WRN checkpoint, nên ưu tiên tái sử dụng thay vì
chia cùng một job sang nhiều tài khoản. Các workspace không ghép VRAM cho một model.
Rate A10 4 core/32 GiB đã ghi ở pilot là 1,5452 USD/giờ; truy vấn lại SDK trước job và giữ
reservation theo timeout, gồm cả retry. Tiền thực và reservation được báo riêng.

Cấu hình thiết kế: [mask-improvement-next-stage-v1.json](../configs/experiments/modal/mask-improvement-next-stage-v1.json).
V6 được giữ nguyên. Gate lịch sử `rice` vẫn failed; ba nhóm public mới không thay thế xác
nhận độc lập hoặc tạo thêm quyền nộp private.
