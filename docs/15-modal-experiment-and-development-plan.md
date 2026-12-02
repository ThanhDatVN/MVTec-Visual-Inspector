# Kế hoạch thử nghiệm và phát triển với Modal

Ngày lập: **02/12/2026**, múi giờ Asia/Saigon. Nguồn lực: **5 workspace × 30 USD = 150 USD**,
gồm 125 USD cho công việc chính và 25 USD dự phòng. Vòng nghiên cứu tiếp theo tập trung vào
chất lượng phân vùng, quyết định ảnh, chi phí suy luận và kiểm chứng ngoài dữ liệu đã dùng.

Các giai đoạn dưới đây là công việc dự kiến. Chốt cấu hình, phân chia dữ liệu, họ giả thuyết và
quy tắc quyết định trong một commit **trước batch chính thức**; đó mới là mốc pre-registration.
Quy tắc mới áp dụng cho vòng này, không thay đổi kết luận lịch sử của ADR-17.

Yêu cầu mới hướng tới thứ hạng và nghiên cứu kiến trúc được cụ thể hóa trong
[đề xuất kiến trúc và lộ trình cạnh tranh](16-deep-architecture-research.md), ngày 02/12/2026.
Tài liệu đó đề xuất phân bổ lại phần ngân sách tương lai và ưu tiên SegF1; các kết quả,
reservation đã phát sinh và protocol của các batch cũ dưới đây giữ nguyên.

Batch thực thi R1/R2 ngày 02–03/12/2026 được theo dõi trong
[báo cáo reference và residual pilot](../reports/18-modal-reference-and-residual-pilot.md).
R2 đã hoàn tất hai cấu hình nén trên hai category cùng bốn kiểm tra ngữ cảnh bằng trọng số cũ;
chưa có bằng chứng để mở rộng chúng. Các nhánh native CNN, reconstruction đầy đủ và xác nhận
ngoài bốn category vẫn là công việc tiếp theo, không phải kết quả đã hoàn tất.

Ngày 03/12 mở [screen policy mask trên đủ tám category](17-eight-category-mask-screen.md),
protocol `released-superadd-full-mask-screen-v1.json`, commit `aa734e5`. Chỉ infer bốn category
còn lại, giữ mask rule đã khóa và continuous map M02; trần mới 8 USD ở workspace 1, tối đa hai
A10 đồng thời. [Báo cáo 19](../reports/19-eight-category-mask-screen.md) ghi trạng thái và kết quả;
chưa có xác nhận độc lập hoặc submission mới từ screen phát triển này.

Đợt chạy đầu M00–M01 ngày 02/12/2026 đã có [báo cáo và số đo thực](../reports/15-modal-pilot.md).
Các bước screen/confirmation M03–M08 và tái lập learned head lịch sử của M02 tiếp tục là kế hoạch.
Pilot độc lập M03a/M04a đã hoàn tất như ghi bên dưới. Prototype hiện giữ A10,
tile batch 2; L40S nhanh hơn nhưng cần kiểm tra độ nhạy số học trên dữ liệu lớn hơn.

M02a đã bắt đầu theo `configs/experiments/modal/baseline-v1.yaml` (commit `1d45db3`), trần 8 USD.
Đây là kiểm tra từng thành phần full-bank; chưa phải tái lập learned head v6. CPU Modal lấy ảnh
từ nguồn công khai và chỉ ghi các file train/validation/test_public khớp SHA-256 đã khóa, nhằm
tránh upload khoảng 15 GiB ảnh từ máy. Gói upload chỉ chứa manifest và dự đoán đối chứng cũ.
Snapshot tối 02/12/2026: đã chấm đủ 8 category, 7 qua gate. `rice` lệch AU-PRO −0.003054 nên
controller ban đầu dừng trước `wallplugs`; control `wallplugs` chạy sau đã qua gate.
Audit public-input/model/seed/evaluator đạt; thay backend attention
ở inference không đạt tín hiệu 25% trên validation để đổi backend. Fit lại trên A10 đã cho bank,
mean, norm và 12 map validation trùng khớp tuyệt đối ở định dạng lưu trữ. Gate lịch sử
`rice` vẫn giữ failed; chưa chạy screen/confirmation toàn hệ thống.
Xem [báo cáo M02a](../reports/16-modal-full-bank-baseline.md).

Nhánh pilot mới `matched-head-pilot-v1` mở riêng M03a/M04a trên `fruit_jelly`: category này đã qua
đối chiếu lịch sử, còn fit A10 đã chứng minh tái lập nội bộ. Logistic control và CNN được học lại
trên cùng cache/fold/generator, nên so sánh không dùng số RTX 3050 làm baseline. Kết quả M02 ở
`rice` giữ nguyên failed; pilot không cho phép promote recipe hay tuyên bố tái lập v6. Phải qua
screen bốn category và kiểm chứng tiếp trước mọi kết luận cải thiện toàn hệ thống.

Pilot dùng workspace 1 để tận dụng data/checkpoint: tối đa 2 USD cache từ quỹ M03, 0.5 USD CPU
head từ quỹ phát sinh/artifact, tổng vẫn dưới phân bổ chính 25 USD của workspace. Hyperparameter
và hai policy threshold khóa ở `configs/experiments/modal/matched-head-pilot-v1.json` trước batch.
Trước khi quan sát chỉ số head thật, khai báo thêm CNN2 trong `matched-head-cnn2-pilot-v1.json`:
cùng cache/crop/seed, dùng hai map DINO mean và WRN thay cho năm map. Đây là cấu hình head thứ hai
và cuối trong pilot family; không đổi hyperparameter theo test. Hai lượt CPU và runtime checks có
tổng envelope thấp hơn 0.5 USD; không sinh thêm feature GPU cho ablation này.

Kết quả M03a/M04a: CNN5/CNN2 tăng AU-PRO so với LR2 học lại, nhưng đều giảm F1 mask ở cả
hai policy đã khóa. Đóng pilot dùng CNN tạo mask với kết quả âm; không quét thêm threshold trên test.
Follow-up CPU đăng ký sau pilot (`head-hybrid-followup-v1.json`, commit `6e99c13`) kiểm tra đúng
thiết kế v6 có sẵn: map học được và mask v5 sao chép. CNN5 đạt AU-PRO 0.5725 so với LR2 0.5218
và max-rule 0.5574; SegF1 chung 0.5472, SHA mọi mask sao chép trùng nhau. Mask cũ báo lỗi 20/20
ảnh normal của category này, khác với quyết định ảnh từ score đã hiệu chuẩn. Đây là tín hiệu
phát triển map-only trên một category, chưa qua screen và chưa promote recipe.
Đợt tiếp theo cần khóa screen map-only trên bốn category ở mục 4.1, dùng CNN5 cố định và cả
LR2/max-rule làm đối chứng, cùng mask v5; không chọn cấu hình theo kết quả `fruit_jelly` lần nữa.
Đánh giá quyết định ảnh phải giữ calibration normal riêng và báo FP/TN thay vì dựa vào ClassF1.
Chi tiết, giới hạn và chi phí: [báo cáo head pilot](../reports/17-modal-matched-head-pilot.md).

## 1 Hiện trạng và đích cải tiến

Baseline v6 gồm tiled DINOv3 ViT-H+ ở scale 0.625, tile 640, block 7/15/23/31, bank 100k mỗi
block; WRN50 PatchCore 1280, bank 10k; chuẩn hóa P95; max fusion và MaskRule cho mask;
logistic head hai đầu vào cho map. [Báo cáo cuối](../reports/00-final-report.md).

| Chỉ số server | Private | Private mixed |
|---|---:|---:|
| AU-PRO@0.05 | 62.97 | 60.73 |
| SegF1 | 53.76 | 51.67 |
| ClassF1 | 79.28 | 79.45 |

| Điểm yếu đã đo | Việc cần kiểm chứng |
|---|---|
| Mask v6 báo lỗi khoảng 66% normal trên `test_public` | Tách quyết định ảnh khỏi mask; đo recall và FPR, không chỉ ClassF1 |
| Head làm `fruit_jelly` giảm AU-PRO 0.557 → 0.458 | Đối chứng lỗi tổng hợp và head mới bằng cùng dữ liệu |
| SegF1 server thấp hơn development 8–9 điểm | Chọn cấu hình trong inner fold và cần tập xác nhận mới |
| `can` có SegF1 gần 0; DINOv3 yếu ở pixel trên mọi scale đã thử | Giữ như ca khó riêng, không hứa GPU lớn sẽ sửa được quang học |
| Artifact/API hiện chỉ đóng gói PatchCore | Thêm serializer và inference pipeline cho composite model |

Snapshot rà soát có **536 run hoàn tất, 1 run thất bại**. CSV tổng hợp có 421 dòng, thiếu 115
run (96 PatchCore, 19 tiled kNN). Registry gốc là nguồn cho bảng vòng mới. Tham khảo
[41 kết quả âm tính](../reports/14-negative-results.md) trước khi mở lại một hướng đã đóng.

## 2 Nạp thông tin xác thực

Modal cần **token ID và token secret** cho mỗi workspace. Biến chính thức là `MODAL_TOKEN_ID`
và `MODAL_TOKEN_SECRET`, ưu tiên hơn profile `.modal.toml`.
[Modal config](https://modal.com/docs/sdk/py/latest/config).

`.env` ở gốc repo đã có các ô trống; điền trực tiếp bằng trình soạn thảo:

```dotenv
MVI_MODAL_ACCOUNT=1
MVI_MODAL_1_TOKEN_ID=
MVI_MODAL_1_TOKEN_SECRET=
# Tương tự cho tài khoản 2, 3, 4, 5.
```

Xác nhận mỗi cặp thuộc đúng workspace có credit tương ứng. Năm token cùng workspace vẫn dùng
chung một quỹ. Kiểm tra credit còn lại và ngày hết hạn trong dashboard trước pilot.

Virtualenv `.venv-modal` dành cho xác thực/khởi chạy, độc lập với `.venv` của mô hình:

```powershell
# Tái tạo trên máy khác.
py -3.11 -m venv .venv-modal
.\.venv-modal\Scripts\python.exe -m pip install -r requirements-modal.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }

# Chỉ kiểm tra ô đã điền, không gửi request.
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --check

# Sau khi điền token: đọc danh sách app để kiểm tra quyền.
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 1 -- modal app list
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 2 -- modal app list
```

`--check` hiện `empty`, `incomplete` hoặc `configured`, trả exit code 2 nếu tài khoản được chọn
chưa đủ cặp. `configured` chỉ xác nhận ô có nội dung; chưa xác nhận token hợp lệ.
`--account N` ưu tiên hơn `MVI_MODAL_ACCOUNT`. Biến cùng tên trong process ưu tiên hơn `.env`.

Launcher chỉ ánh xạ cặp được chọn sang hai biến Modal chuẩn trong **tiến trình con**, loại bỏ
auth API/OAuth/profile cũ và token tài khoản khác khỏi môi trường con. Tiến trình cha và
`~/.modal.toml` không bị sửa. Chỉ `HF_TOKEN` và `INSPECTOR_DATA_ROOT` được lấy thêm từ `.env`.
Helper không in token; tránh chạy các lệnh dump toàn bộ environment của child.

`.env` và `.env.*` được Git/Docker loại trừ; `.env.example` chỉ có ô trống được theo dõi.
Modal Image tương lai phải thêm source theo danh sách cho phép (`src`, `configs`, script cần
thiết), không upload cả repo. Token xác thực phía client; worker GPU không cần cả năm cặp token.

## 3 Ngân sách và phần cứng

Đơn giá tra ngày 02/12/2026 từ [Modal Pricing](https://modal.com/pricing). Giả định worker dùng
**4 physical CPU core và 16 GiB RAM**: CPU 0.0000131 USD/core/giây, RAM 0.00000222 USD/GiB/giây.
RAM hệ thống và VRAM GPU là hai tài nguyên khác nhau.

| GPU | GPU USD/giờ | GPU cộng CPU và RAM USD/giờ | Giờ với 25 USD |
|---|---:|---:|---:|
| L4 | 0.7416 | 1.0581 | 23.63 |
| A10 | 0.9900 | 1.3065 | 19.14 |
| L40S | 1.9908 | 2.3073 | 10.84 |

Đây là dự toán, chưa gồm khởi tạo, CPU/RAM dùng thêm, lưu trữ, truyền dữ liệu hoặc retry.
Pilot cập nhật lại đơn giá và usage thực trước batch lớn. Với giả định trên, L40S cần nhanh hơn
L4 khoảng **2.18 lần** mới có chi phí hoàn thành thấp hơn.

| Tài khoản | Phân công và trần chi chính bằng USD | Dự phòng |
|---|---|---:|
| 1 | M01 pilot 4; M02 baseline 8; M03 cache 10; chuẩn hóa artifact 3 | 5 |
| 2 | M04 head: pilot 6; screen 9; kiểm tra ứng viên 8; CPU phát sinh 2 | 5 |
| 3 | M05 reconstruction: pilot 4; screen 9; mở rộng ứng viên 12 | 5 |
| 4 | M06 hiệu suất: profile 5; tối ưu tính toán 8; nén bank hoặc student 12 | 5 |
| 5 | M07 kiểm chứng: seed 12; robustness 5; dữ liệu mới 6; báo cáo phát sinh 2 | 5 |
| **Tổng** | **125** | **25** |

Trần không phải yêu cầu tiêu hết. Nhánh dừng sớm chuyển job sang kiểm chứng sau khi cập nhật
ledger; không giả định credit chuyển giữa workspace. Giữ tài khoản 5 cho kiểm chứng đến khi có
ứng viên qua screen. CPU bootstrap, chọn ngưỡng và hậu xử lý ưu tiên local.

Đặt Workspace Usage Budget theo credit thực còn lại, tối đa 30 USD; nếu dashboard cho phép,
đặt net Spend Limit bằng 0 để tránh phát sinh ngoài credit. Dừng giao job chính khi đạt 25 USD.
Usage Budget tính trước credit; Spend Limit tính tiền sau credit. Environment budget chỉ có ở
Team/Enterprise. [Modal Budgets](https://modal.com/docs/guide/budgets).

Worker tương lai dùng `min_containers=0`, `max_containers=1`/tài khoản trong pilot, timeout theo
job. Chỉ tăng concurrency sau khi đo chi phí. Estimated/actual cost có cột riêng; ledger trong
code không thay thế budget dashboard. Tải/giải nén data và checkpoint bằng CPU trước khi cấp GPU.

## 4 Protocol cho vòng mới

### 4.1 Dữ liệu và phân chia

Fit trên `train/good`; validation normal dùng normalization/calibration. Ảnh dùng học head nằm
ngoài bank tạo feature của chính ảnh đó. Lỗi tổng hợp chỉ sinh trên normal đã giữ ra này.
Không dùng test để fit bank, học head hoặc cập nhật mô hình.

`test_public` là development đã sử dụng. Tạo object ID/capture-condition manifest cố định,
chia **3 outer folds**, phân tầng normal/anomalous theo category; toàn bộ capture của một vật
thể ở cùng fold. Mỗi lần chọn cấu hình trên hai fold rồi chấm fold còn lại, thu dự đoán ngoài
fold cho mọi object. Đây là development có kiểm soát lựa chọn, không phải held-out mới.

Screen trên `fruit_jelly`, `sheet_metal`, `vial`, `walnuts`, seed 0; `can` là diagnostic riêng.
Chỉ ứng viên qua gate chạy đủ tám category. Screen ưu tiên điểm yếu đã biết nên không dùng nó
để tuyên bố tổng quát hóa.

Tập xác nhận mới dự kiến: MVTec AD classic `carpet`, `screw`, `bottle`, `transistor`, **chỉ khi
audit chứng minh chưa dùng các category này trong dự án**. Nếu đã dùng, thay theo tiêu chí
texture/defect mảnh/đồ vật/arrangement trước khi xem test. Khóa danh sách và hash trước lần chấm
đầu tiên. Đây là chuyển giao domain, không xác nhận riêng cho ánh sáng AD 2.

Hai private split AD 2 đã có S1/S2 và protocol cũ đã dùng hết hai lượt. Vòng này không cần thêm
upload. Nghiên cứu sau muốn submit phải có protocol mới và ghi rõ dữ liệu đã xem; compute không
tạo thêm dữ liệu kiểm chứng độc lập.

### 4.2 Chỉ số và gate

Chấm bằng evaluator repo ở native resolution, normal images góp negative pixels. Bảng
development dùng 0..1; bảng server lịch sử dùng 0..100, ghi rõ. Tách image decision triển khai
khỏi ClassF1 suy từ mask. Báo regular/shift/all, từng category và macro.

| Mục tiêu | Chỉ số chính | Bảo vệ |
|---|---|---|
| Map/mask | AU-PRO@0.05, SegF1 server-style | per-category, regular/shift/all, FPR normal |
| Quyết định ảnh | Recall tại ngưỡng khóa từ normal-validation | realized FPR, FP/TN, effective bound, `target_met` |
| Hiệu suất | USD/job, p50/p95/p99, images/giây | accuracy, peak VRAM/RSS, cold-start riêng |

Quy tắc khóa trước vòng mới:

- **Screen:** macro AU-PRO hoặc SegF1 ngoài fold tăng ≥0.01; chỉ số còn lại giảm ≤0.01;
  không category nào giảm >0.05. Chọn tối đa một ứng viên/nhánh. Đây là gate thực dụng.
- **Accuracy:** tám category, seeds 0/1/2; macro AU-PRO hoặc SegF1 tăng ≥0.02 so với v6 cùng
  protocol, chỉ số còn lại giảm ≤0.01. Không category nào giảm >0.03 ở mean ba seed. CI paired
  95% của gain chính phải loại 0; Holm trong họ giả thuyết đã khóa.
- **Image decision:** so với image-score baseline khóa tại M02, recall tăng ≥0.05, realized
  FPR tăng ≤0.01, kèm CI và số mẫu. Không tuyên bố đạt 1% khi `target_met=false`. Đo thêm ranking
  để phân biệt tách lớp tốt hơn với dịch ngưỡng trên cùng đường ROC.
- **Hiệu suất:** p95 giảm ≥30% hoặc USD/job giảm ≥25%; macro AU-PRO/SegF1 mất ≤0.005, mỗi
  category mất ≤0.02. Đo cùng thiết bị, ảnh, warmup và concurrency. Định dùng laptop phải đo lại
  trên laptop, không suy tốc độ từ GPU cloud.
- **Dừng:** hết quỹ nhánh, leak, baseline không tái lập hoặc NaN chưa giải thích thì dừng.
  Không qua screen sau tối đa hai cấu hình thì đóng hướng, ghi negative/null result.

Bootstrap **10.000 lần**, paired theo object, giữ các capture cùng nhau, phân tầng normal/anomalous.
Báo CI theo object từng seed và CI phân cấp qua ba seed, nêu giới hạn chỉ ba lần fit. Họ kiểm
định cuối tối đa ba giả thuyết: head, reconstruction và hiệu suất. Cấu hình chọn trong inner
fold; không chọn lại bằng outer fold. Tập xác nhận mới chỉ đánh giá recipe đã khóa.

## 5 Các giai đoạn thực hiện

### M00 Điều kiện chạy và protocol

Local CPU, dự kiến 1–2 ngày làm việc, trước mọi GPU job.

| Bước | Việc cần làm | Kiểm chứng và đầu ra |
|---|---|---|
| M00.1 | Xác nhận năm workspace, credit và giới hạn; điền `.env`; đọc app list | Trạng thái auth, không lưu token trong manifest |
| M00.2 | Seed synthetic từ hash category/image/variant ổn định, thay index category trong CLI | Chạy riêng, đảo thứ tự, chia job cho cùng bytes ảnh |
| M00.3 | Cache key có recipe, source hash, train split, seed, generator/version, variants | Đổi yếu tố phải sinh key mới, không dùng `done.json` vô điều kiện |
| M00.4 | Mask path tương đối; save/load TiledKNN bank, mean, norm và config | Round-trip giữ map trong tolerance; checksum sai bị từ chối |
| M00.5 | Caller bỏ reference model trước `empty_cache` khi đổi DINO sang WRN | RSS/VRAM trước/sau release, không tích lũy qua category |
| M00.6 | Xuất 536 run gốc sang bảng mới ở `reports/studies/modal/` | Danh sách 115 run chênh lệch; không chỉnh tay số lịch sử |
| M00.7 | Object folds, data-role manifest, analysis script và họ giả thuyết | Audit split/group/hash, commit trước batch chính |
| M00.8 | Image-score control v6 với calibration normal | FPR/recall theo category/condition, tách khỏi mask mark |

Sửa seed/generator đổi dữ liệu học head: đặt phiên bản mới, chạy lại logistic control cùng data
trước khi quy gain cho head mới. Frozen recipe v1..v6 giữ nguyên; thử nghiệm dùng overlay mới
dưới `configs/experiments/modal/`.

### M01 Pilot phần cứng và Linux image

Tài khoản 1, trần **4 USD**, dự kiến nửa ngày triển khai/chạy thử.

1. Xây Linux image đúng commit, pin bộ PyTorch/torchvision/timm tương thích, OpenCV/evaluator và
   checkpoint checksum. Không bê nguyên lock Windows/CUDA sang Linux. Launcher local không cần torch.
2. Volume data/checkpoint và Volume kết quả riêng từng workspace; chỉ tải category được giao.
   Đồng bộ kết quả qua host hoặc bucket riêng bằng checksum, không giả định Volume xuyên workspace.
3. Smoke dữ liệu giả và một ảnh thật; ghi GPU, bf16 support, version, I/O, NaN/Inf. Giữ bf16
   backbone DINOv3 vì fp16 đã có overflow trong dự án.
4. Subset cố định `sheet_metal` và `walnuts`: 16 train normal, 8 validation normal, 12 ảnh
   development/category. L4/A10/L40S, tile batch 2; ba job tối đa 10 phút/job. Chỉ đo phần cứng;
   bank effective nhỏ do subset không dùng kết luận accuracy.
5. Trên GPU có USD/job thấp nhất, thử batch 4 rồi 8, tối đa 5 phút/job. Kiểm tra tương đương
   map/metric trước khi thay batch ở thí nghiệm chính.

Đầu ra `reports/studies/modal/pilot.json`: fit/extract/kNN/evaluate/I/O, RSS/VRAM, projected và
actual USD. Gate: không NaN, retry khôi phục được, chi phí đủ phần còn lại. Chọn theo USD/job.

### M02 Tái lập v6

Tài khoản 1, trần **8 USD**. Seed 0, đủ tám category, train/validation/`test_public`. Reuse cache
chỉ khi key/provenance khớp. Lưu map DINO, WRN, fusion, head, mask và image score riêng.
Head CPU dùng tham số/cache nguồn khớp hoặc tái tạo có provenance.

Proxy gốc: `reports/studies/fusion-head/hybrid_check.json`, AU-PRO macro all khoảng **0.587**,
SegF1 all khoảng **0.609**. So từng category với bảng nguồn. Sai lệch >**0.003** ở AU-PRO hoặc
SegF1 phải giải thích trước nghiên cứu. Nếu M00 đổi synthetic protocol, giữ cả v6 nguyên thủy
và logistic control mới; không quy chênh lệch do data mới cho phần cứng.

Đầu ra: regular/shift/all, seed/spec/checkpoint/hardware; image AUROC/AUPR, FP/TN/TP/FN tại
ngưỡng validation, guard-refused. Image score baseline khóa ở đây cho gate quyết định ảnh.

### M03 Cache và job có thể tiếp tục

Tài khoản 1, trần **10 USD** cache, **3 USD** serializer/phát sinh; CPU ưu tiên local.

- Hai fold train normal ổn định: fit bank trên fold còn lại, tạo feature cho normal giữ ra và
  synthetic trên chính ảnh đó. Control và candidate cùng assignment.
- Cache từng block DINO và map WRN; token feature giảm chiều chỉ lưu nếu head cần và đã dự toán
  dung lượng. Projection chỉ fit trên train normal.
- Key: content/split manifest, fit/head fold, backbone/checkpoint hash, transform/scale/tile,
  layer, dtype, bank seed, generator/version/variant và source hash. Execution metadata gồm
  GPU/batch/chunk/version riêng; đổi nó phải kiểm tra tương đương số học.
- Checkpoint sau fit và từng shard ảnh; `.partial` đổi tên nguyên tử khi xong. Marker có key,
  file list và checksum. Retry không fit lại phần hoàn tất.
- Worker là category × seed × recipe; thư mục output riêng. Controller local ingest sau checksum;
  không cho nhiều worker ghi chung CSV/log. Tối đa một retry tự động, tính cả retry vào ledger.

Modal có thể preempt Function và chạy lại cùng input; checkpoint/idempotence là điều kiện vận
hành. [Modal Preemption](https://modal.com/docs/guide/preemption). Đầu ra: serializer, cache
schema, kiểm thử chia job/resume và `job_ledger.jsonl`. Dùng raw grid/quarter-map thay vì đồng bộ
native private TIFF của submission cũ cho công việc head.

### M04 Head và lỗi tổng hợp

Tài khoản 2: pilot **6 USD**, screen **9 USD**, ứng viên **8 USD**, CPU phát sinh **2 USD**.
Giả thuyết: head không gian nhỏ và synthetic phù hợp hơn cải thiện map/mask, giảm loss `fruit_jelly`.

1. Giữ logistic hai đầu vào, đối chứng generator hiện tại với **một** generator cải tiến:
   blob/stroke cộng biến dạng cục bộ, thay đổi tương phản nhỏ; mask đúng vùng thay đổi. Dùng ROI
   khi đáng tin; không vẽ theo nhãn lỗi thật trên test. Khóa hỗn hợp trên train/synthetic validation.
2. Với generator khóa, so logistic control với CNN nhỏ: hai conv 3×3, output 1×1, đầu vào các
   distance map từng DINO block và WRN. Dưới 100k tham số, tối đa 2.000 optimizer steps;
   early stopping trên synthetic holdout. Không dùng test mỗi epoch.
3. Chấm hai threshold policy đã khai báo: normal-validation và synthetic-validation. Gain chọn
   bằng nhãn development chỉ được chọn trong inner fold, ghi rõ development-selected. Không
   mặc định sigmoid 0.5 tốt cho lỗi thật; E23 đã cho mask kém ở cách làm đó.
4. Screen bốn category seed 0, báo riêng `fruit_jelly`/`vial`; tối đa một ứng viên sang tám
   category. Một quy trình chung có thể học tham số từng category như baseline, nhưng không
   chọn head khác theo test từng category.
5. Nếu generator/head không qua gate sau hai cấu hình thì đóng nhánh. Token-feature head chỉ
   là bước sau, mở khi distance-map head có tín hiệu và còn quỹ; không bắt buộc trong vòng này.

Đầu ra: ablation generator/head, curves, weights/calibration, bảng ngoài fold và failure taxonomy.
Minh họa dataset chỉ lưu local theo quy tắc repo.

### M05 Reconstruction đặc trưng normal

Tài khoản 3: pilot **4 USD**, screen **9 USD**, mở rộng **12 USD**.

1. Pin commit [INP-Former chính thức](https://github.com/luow23/INP-Former), dependencies và
   checkpoint; comparator `owner=lib`, ghi mọi sửa cho AD 2. Bắt đầu cấu hình DINOv2 ViT-B
   tương thích implementation, chưa mở ngay sang H+.
2. Pilot `walnuts` và `fruit_jelly`, normal-only. Input aspect-preserving hoặc tiled có config;
   tránh vô tình mất lỗi mảnh do square resize. Warmup 100 step, tối đa 2.000 step hoặc
   30 phút/category, điều kiện đến trước.
3. Screen bốn category với một learning rate/input policy khóa trước; tối đa 10.000 step hoặc
   90 phút/category. Early stopping normal-validation, chấm test một lần ở checkpoint chọn.
4. Chấm reconstruction đơn độc và max fusion P95 với v6 như hai cấu hình khai báo; chọn trong
   inner fold. Gain fusion kèm giá tăng latency.
5. Chỉ qua screen và dự toán đủ mới chạy tám category seed 0; M07 nhận tối đa một recipe.
   Nếu chỉ thắng một category, ghi kết quả chuyên biệt. Không thay toàn hệ thống từ ca riêng.

Đầu ra: comparator tái lập được, training curve, cost/runtime, maps và delta. CAE pixel
reconstruction cũ đã đóng trong K1 nên không cấp quỹ huấn luyện lại hướng đó.

### M06 Tối ưu suy luận

Tài khoản 4: profile **5 USD**, tối ưu tính toán **8 USD**, nén bank hoặc student **12 USD**.

1. Profile decode/resize, DINO forward, WRN forward, kNN, fusion/head và morphology; cold-start
   tách warm inference. Cùng tập ảnh khi so GPU/cấu hình.
2. Chính xác trước: tile batch 2/4/8, query/bank chunk, resident bank, giảm CPU/GPU transfer.
   So raw distance/native metric cùng ảnh. Giữ bf16 backbone và fp16 bank theo nguyên tắc v6.
3. Nếu kNN chiếm thời gian, thử 100k → 50k với đúng subsample/seed; 25k chỉ mở khi 50k qua gate.
   Bank thay đổi cần hiệu chỉnh lại P95 trên cùng validation normal.
4. Nếu backbone chiếm đa số và nén bank không đủ, dành phần còn lại cho một student nhỏ:
   tối đa 30 phút pilot/category, 3 giờ screen. Teacher tạo supervision trên normal/synthetic
   train; không distill test. Tối ưu đã qua gate thì ưu tiên kiểm chứng, không bắt buộc student.
5. Warmup 10 ảnh; đo ≥100 ảnh/category hoặc cả split nếu nhỏ hơn, concurrency 1, CUDA sync đúng
   chỗ; báo model-only và end-to-end p50/p95/p99. Đo lại laptop nếu target triển khai laptop.

Đầu ra: Pareto accuracy/p95/VRAM/USD-job và một recipe hiệu suất qua gate.

### M07 Kiểm chứng và transfer

Tài khoản 5: seeds **12 USD**, robustness **5 USD**, data mới **6 USD**, báo cáo phát sinh **2 USD**.

1. Khóa tối đa một accuracy candidate và một speed candidate. Dự toán baseline/candidate trên
   tám category, seeds 0/1/2; reuse seed 0/cache đã xác minh. Vượt 12 USD thì giảm số candidate,
   không bỏ seed hoặc baseline đối xứng để giữ nhiều nhánh.
2. Giữ outer-fold predictions, lập per-category/regular/shift/all, paired object bootstrap
   10.000 lần và Holm family. Macro theo category, không gộp pixel để category lớn chi phối.
3. Robustness baseline/candidate: `fruit_jelly`, `sheet_metal`, `walnuts`, seed 0; blur/exposure/
   translation severity 0 và hai mức quanh điểm gãy E08. Corruption seed theo image ID; ngưỡng
   giữ từ clean validation. Báo accepted/refused, FPR, recall.
4. Chỉ khi recipe cuối khóa mới chạy bốn category data mới đã audit, seeds 0/1/2. Không chỉnh
   recipe bằng test mới. Transfer thất bại thì chỉ kết luận development gain.
5. Không đủ gate/thống kê/quỹ thì ghi negative/null result; không nâng hạng nhờ một seed thuận lợi.

Đầu ra: bảng ba seed, CI, Holm, robustness, transfer, chi phí và quyết định adopt/reject.

### M08 Artifact và báo cáo

Local CPU là chính; smoke GPU chỉ dùng phần quỹ đã phân bổ còn cần thiết.

- Artifact version mới: banks/weights, checkpoint IDs, transform/head, calibration/MaskRule,
  guards và provenance; save/load không thực thi pickle không tin cậy.
- `Inspector` tải composite model, trả image score/decision, map, mask, refusal, latency riêng.
  Image mark phục vụ benchmark không được coi là quyết định deploy đã hiệu chỉnh.
- Kiểm thử artifact round-trip, cùng input/cùng output, checksum, ngưỡng frozen và API smoke.
  Core CI vẫn không cần GPU; Linux GPU smoke cho thay đổi inference.
- Cập nhật MODEL_CARD, negative-results, notebook driver, báo cáo và clean-checkout commands.
  Hoàn tất khi người khác có thể fit/load/score đúng recipe và đọc chi phí/giới hạn/kết luận.

Không có candidate qua gate thì v6 giữ kết quả chính; vòng Modal vẫn kết thúc bằng báo cáo âm
tính và những cải tiến hạ tầng đã xác minh.

## 6 Job manifest và kết quả

```text
configs/experiments/modal/      cấu hình mới, không token
reports/studies/modal/          bảng, protocol manifest và quyết định
reports/runs/<run_id>/          spec và số liệu theo registry
artifacts/modal/                ledger, cache, banks, weights, maps bị Git loại trừ
```

Job chứa stage, account alias 1..5, recipe/config/source hash, category/seed, split/content
manifest, fit/head folds, checkpoint hash, GPU/CPU/RAM, timeout, expected USD, parent cache IDs,
status/retry, thời gian, actual usage và artifact checksums. Không serialize token hay toàn bộ
environment. Account alias là nơi chạy, không tham gia seed; chuyển workspace không đổi ảnh
synthetic hoặc assignment. Controller ingest checksum và chống duplicate run ID.

`.env` chỉ chứa xác thực và đường dẫn local. Controller, worker, ledger enforcement và các bước
M00–M08 là công việc phát triển tiếp theo; file kế hoạch không tự triển khai các thành phần đó.

## 7 Lịch triển khai theo gate

| Từ lúc bắt đầu | Công việc | Điều kiện chuyển tiếp |
|---|---|---|
| Ngày làm việc 1–2 | M00 và audit | Seed/cache/resume đúng, protocol khóa |
| Ngày 3 | M01 phần cứng | Không NaN, chi phí/retry đo được |
| Ngày 4–5 | M02–M03 | Baseline khớp, cache/ledger dùng được |
| Ngày 6–9 | M04/M05/M06 độc lập | Mỗi nhánh tối đa một ứng viên qua screen |
| Ngày 10–12 | M07 | Seed, robustness, transfer trên recipe khóa |
| Ngày 13–14 | M08 | Artifact/API/tài liệu tái lập đạt |

Đây là thời gian kỹ thuật, không phải GPU chạy liên tục 14 ngày. Gate chưa đạt thì lùi lịch;
cắt nhánh phụ trước khi cắt kiểm chứng. Các Modal job độc lập không cần distributed training
hoặc ghép VRAM giữa năm tài khoản.

Việc đầu tiên sau điền token: `--check`, đọc `modal app list`, đặt budget dashboard, hoàn tất
M00 và commit protocol, rồi chạy M01 tối đa 4 USD. Chỉ mở giai đoạn sau khi gate trước đạt.

## 8 Tài liệu nguồn

- [Báo cáo v6 và giới hạn](../reports/00-final-report.md).
- [E21–E23 và server](../reports/13-ad2-localization-and-server.md).
- [ADR-17](07-risks-and-decisions.md), [kế hoạch cũ](11-experiment-plan.md).
- [Modal config](https://modal.com/docs/sdk/py/latest/config),
  [pricing](https://modal.com/pricing), [budgets](https://modal.com/docs/guide/budgets),
  [preemption](https://modal.com/docs/guide/preemption), [volumes](https://modal.com/docs/guide/volumes).
- [INP-Former official implementation](https://github.com/luow23/INP-Former).
