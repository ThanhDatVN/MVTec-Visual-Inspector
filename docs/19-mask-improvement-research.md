# Giải pháp cải thiện mask sau pilot native CNN

Ngày cập nhật: **03/12/2026**, Asia/Saigon.

Ưu tiên tiếp theo là **sửa cơ chế tạo mask và học residual feature nhiều kênh**, giữ backbone
DINOv3 hiện tại. Thử một thay đổi hậu xử lý nhỏ trước, sau đó thử decoder phân vùng nhận
chênh lệch giữa feature truy vấn và feature normal gần nhất. Nhánh native CNN có giá trị làm
tín hiệu chi tiết, nhưng phép max-fusion cùng mask rule cũ đã thất bại.

Đích kỹ thuật là SegF1 trên đủ tám category, đồng thời kiểm soát ClassF1 và ảnh shift.
VAND 4.0 xếp hạng Industrial Track theo thứ hạng SegF1 của hai tập private, không theo AU-PRO.
[Quy tắc chính thức, mục 3.3](https://arxiv.org/html/2610.04392v1).
Mốc hạng 100 trên bảng mà người dùng nhắm tới vẫn chưa được xác định; không quy một mức
AU-PRO hay một pilot public thành thứ hạng đó.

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
512×512 cho tile 1024. Chỉ dùng sáu ảnh train normal; chưa có bước optimizer, full bank 10k,
cache synthetic hay lượt train/evaluate head. Các phần đó vẫn là công việc tiếp theo.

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

## Thứ tự công việc và ngân sách đề xuất

| Workspace | Công việc | Trần mới đề xuất | Điều kiện trước bước sau |
|---|---|---:|---|
| 1 | Component-preserving erosion trên cache cố định | 0,60 USD | Đã chạy và dừng do không đạt screen; tổng cap round 2 thành 15,7/16 USD |
| 3 | Smoke rồi pilot scalar/vector residual trên ba nhóm | 8 USD | Vượt cả scalar control và anchor ít nhất 0,015 macro SegF1; không nhóm giảm quá 0,03; regular/shift không giảm |
| 2 | Đối chứng checkpoint ISVL++ đầy đủ | 6 USD | Pin code/weights/threshold, normal parity và dự toán trước inference; cap cộng dồn 19,5/24 USD |
| 4 | Đánh giá đủ tám nhóm cho một ứng viên mask đạt pilot | 6 USD | Tính lại dự toán từ runtime pilot; khóa cùng policy trước chạy |
| 5 | Dự phòng refinement hoặc một seed lặp lại | 4 USD | Chỉ mở khi có ứng viên vượt gate, không chạy sweep diện rộng |

Tổng envelope mới đề xuất **24,60 USD**. Phần CPU 0,60 USD và smoke 0,80 USD thuộc trần vector
8 USD đã được mở trong báo cáo 22; các nhánh còn lại chưa khởi chạy. Compute đo được của hai
bước khoảng 0,082 USD, không phải hóa đơn; reservation và SDK metering được ghi riêng.
Workspace 3 đã có data của hai nhóm pilot và WRN checkpoint, nên ưu tiên tái sử dụng thay vì
chia cùng một job sang nhiều tài khoản. Các workspace không ghép VRAM cho một model.
Rate A10 4 core/32 GiB đã ghi ở pilot là 1,5452 USD/giờ; truy vấn lại SDK trước job và giữ
reservation theo timeout, gồm cả retry. Tiền thực và reservation được báo riêng.

Cấu hình thiết kế: [mask-improvement-next-stage-v1.json](../configs/experiments/modal/mask-improvement-next-stage-v1.json).
V6 được giữ nguyên. Gate lịch sử `rice` vẫn failed; ba nhóm public mới không thay thế xác
nhận độc lập hoặc tạo thêm quyền nộp private.
