# Sau R47: cô lập calibration, rồi mở rộng độ bao phủ

Ngày 06/12/2026, Asia/Saigon. Đây là kế hoạch nối tiếp [R44–R47](../reports/43-hard-mining-seed-replication.md), viết trước khi chạy R48. Cấu hình, worker và tài liệu này phải có trong commit trước launch. Kết quả mới sẽ ghi ở report riêng, giữ nguyên các gate và kết luận lịch sử.

## Cơ sở và mục tiêu

Bài toán vẫn là phát hiện/định vị lỗi từ ảnh normal, đánh giá map bằng AU-PRO@0,05 ở native resolution và đánh giá mask/image bằng protocol riêng. v6/private là kết quả đã công bố; F7 là đối chứng nghiên cứu, không gọi là tái lập v6. Cache LR2/v6 còn thiếu, rice M02 vẫn FAIL.

Mining riêng đã lặp lại qua seed1/2: macro0,717473→0,753323. Nhưng thay supplier cố định seed0 trong F7 làm macro0,703441→0,679772; wallplugs giảm0,045440. Gain standalone chưa chuyển sang policy ghép. Bonus active giảm, nhưng dữ liệu này chưa chứng minh scale, B-support hay tương quan giữa nguồn là nguyên nhân. Không chọn seed/weight khác sau public.

Ưu tiên đầu tiên là phép thử rẻ trên cache để kiểm giả thuyết scale. Việc mở rộng training qua sáu category và sửa operating point là hai việc tiếp theo có protocol/tài nguyên riêng.

## R48: supplier × mapping, chỉ CPU

Hai category sheet_metal/wallplugs, cùng264 public originals, thứ tự R20, native GT/SHA và AU-PRO sampler2M negatives/seed0/512 thresholds như R47. Không inference teacher hoặc optimizer mới. Dùng đúng PCA `anchor64_s0` R34 và mining `mean_hm` seed0 R42, không dùng checkpoint seed mới để lựa chọn.

| Arm | Supplier | Bonus trước weight/clip |
|---|---|---|
| pca_current | PCA cũ | s−1 trong đơn vị P95 lịch sử |
| mining_current | Mining seed0 | s−1 trong đơn vị P95 lịch sử |
| pca_tail | PCA cũ | (s−q95)/(q99−q95) |
| mining_tail, primary | Mining seed0 | (s−q95)/(q99−q95) |

Mọi arm giữ `B + 0,1 × clip(bonus,0,3) × (B≥1)`. Hai arm current dùng nguyên arithmetic float32 cũ, không fit lại P95. Hai arm tail fit riêng q95/q99 từ **cùng validation/good originals**, cùng native geometry, histogram65.536 bins và quy tắc upper-edge hiện có. PCA normal shard đã normalize; mining normal shard chia đúng P95 đã khóa để về cùng đơn vị public. Không lấy range/histogram từ public hoặc chồng thêm smoothing. Dùng hai lượt đọc để giới hạn RAM theo một original.

q99 phải hữu hạn và lớn hơn q95>0. Normal q95 phải sai lệch với1 không quá0,001 để kiểm việc khôi phục đơn vị cũ. Tail suy biến hoặc replay sai thì dừng; không thêm epsilon, chọn quantile khác hay sửa gate sau khi thấy điểm. Đây là scale của **pixel normal**, không có cam kết image-FPR1% hay robustness ánh sáng.

Thứ tự bắt buộc:

1. Kiểm parent completed/stopped, source SHA, budget và không còn MVI task hoạt động.
2. Fit/khóa normal-tail cả hai category, không mở public array/GT. Kiểm receipt/shard/key/SHA, identity/order/geometry và normal-only split.
3. Replay **cả hai** F7 current trên cả hai category: all/regular/shift sai lệch≤1e−10 so R47. Không chấm tail trước global barrier này.
4. Chấm bốn arm trên cùng native GT; replay lại current ngay trong lượt chấm. Báo all/regular/shift, per-category, bonus support và factorial interaction. Không chọn best arm.
5. Thu metadata/ledger, kiểm source, đóng đúng owned app ID, xác nhận stopped/0 task, tính lại gate bằng local validator.

## Quy tắc quyết định khóa trước R48

Primary luôn là **mining_tail**, cần qua tất cả ba đối chiếu:

| Đối chiếu | Macro all tối thiểu | Worst category tối thiểu | Macro regular và shift |
|---|---:|---:|---:|
| mining_tail − pca_current | +0,01 | −0,01 | ≥0 từng subset |
| mining_tail − mining_current | +0,01 | −0,01 | ≥0 từng subset |
| mining_tail − pca_tail | 0 | −0,01 | ≥0 từng subset |

Đối chiếu thứ hai kiểm ích lợi mapping trong mining; đối chiếu thứ ba ngăn việc gán toàn bộ gain calibration chung cho mining. Interaction `(mining_tail−mining_current)−(pca_tail−pca_current)` là chẩn đoán, không chọn lại primary hoặc đổi gate. PCA-tail tăng nhưng mining-tail fail vẫn là primary FAIL. Với public đã dùng nhiều lần, đây là development screen theo cơ chế, không phải xác nhận độc lập hay nhân quả vật lý ánh sáng.

## Envelope và cách chạy

Account3, cap mới **0,50 USD**, giữ reserve2/main cap25. Đọc gross và rates trực tiếp từ SDK ngay trước launch, gross+cap+reserve phải≤25. CPU4/16GiB, tối đa hai worker mỗi stage: normal200s, replay500s, score1000s; controller0,125CPU/0,5GiB/7200s, retry0. Giữ toàn bộ slot trước spawn, gồm30s overhead/slot. Nếu bound vượt cap thì không launch; không tự tăng cap. Báo worker-active estimate tách billing gross/controller/build/storage/egress. Không thay ledger cũ.

```powershell
.venv-modal/Scripts/python.exe scripts/modal_env.py --account 3 -- modal run scripts/modal_round15_calibration.py
# Mặc định dry-run: kiểm envelope, không reserve/spawn worker.
.venv-modal/Scripts/python.exe scripts/modal_env.py --account 3 -- modal run --detach scripts/modal_round15_calibration.py --no-dry-run
.venv-modal/Scripts/python.exe scripts/modal_env.py --account 3 -- python scripts/modal_round3_collect.py --study round15-tail-calibration
# Sau khi root hoàn tất: --final --app-id <owned ID quan sát từ launch>, rồi closeout/validator.
```

Mã nằm ở `scripts/modal_tail_calibration.py` và `scripts/modal_round15_calibration.py`; contract ở `configs/experiments/modal/round15-tail-calibration-v1.json`. Unit tests kiểm native histogram, bit-exact current formula, split leak, tail suy biến và gate đối chứng. Raw maps/weights/dataset ở private volume; chỉ metadata và metric vào repo. Không tạo mask, promote production hoặc nộp private.

## Mở rộng mining sau phép thử calibration

Thứ tự khóa: **can → fabric → fruit_jelly → rice → vial → walnuts**. Sáu nhóm đã dùng trong nghiên cứu AD2 trước đây; chỉ chưa dùng trong ablation decoder này, không là held-out của toàn dự án. Không bỏ nhóm khó sau khi đọc điểm.

Trước cấp cap training, cần normal-only profile từng category: native geometry/lưới/tokens, số56 originals có sẵn, kích thước cache F32, RSS cả staging, peak VRAM và thời gian teacher/cache-hit. Không suy khả năng chạy từ wallplugs39,6GiB. Quy tắc dự kiến: RSS≤56GiB, allocated VRAM≤60GiB, full-cache hash/bit/stride/loss/gradient/one-update parity trước training; nếu fail, đăng ký cache policy mới trước public, giữ replay control.

Training vẫn paired standard/mining seed0 trước,48 fit/8 selection/8 audit, cùng initialization/draw/dropout,6,84M parameters/500 steps, easy fraction80%/gradient0,1. Chọn checkpoint bằng normal selection và mở audit sau khóa weights. Không đổi layer/width/attention/fraction theo category. Profile thực đo mới dùng để cấp timeout/cap và commit contract; **chưa cấp reservation/cap training trong tài liệu này**. Recipe, budget và gate mở rộng cần khóa riêng trước public; không coi R48 pass là tự động mở training hoặc đủ điều kiện phát hành.

## Mask/image và kiểm chứng triển khai

Normal-shift wall pixel FPR tăng lặp lại qua seed mới, dù recall/AU-PRO tăng. Nhánh mask/image cần full-frame normals nằm ngoài fit của **mọi** supplier, assignment theo original và synthetic cùng fold; báo anomaly recall tại cùng operating point. Không tái dùng simple empty-mask gate đã fail hoặc tối ưu morphology từ public vừa thấy. Ít normal originals không đủ để tuyên bố image-FPR1% bằng số lượng pixel lớn.

Chỉ đề xuất artifact mới sau khi replay LR2/v6 thật, đủ tám category, nhiều seed, robustness và mask/image safeguards theo protocol riêng. Hai private submissions của dự án đã dùng; tài liệu này không mở thêm upload. Kết quả âm tính cũng phải được ghi với chi phí, lỗi execution và giới hạn bằng chứng.

## Cập nhật sau execution R48, giữ nguyên protocol ở trên

[R48](../reports/44-normal-tail-calibration.md) đã được người dùng phê duyệt rõ trần0,50 USD và hoàn tất: primary mining-tail macro0,754847, so PCA-current0,703441/mining-current0,679772/PCA-tail0,703428. Cả ba gate PASS; primary tăng trên cả hai category và macro regular/shift. Hai F7 controls replay12 metrics sai lệch0. Worker-active estimate0,047745 USD, failed0; app stopped/0 task, không unresolved started reservation. Đây vẫn là development evidence trên cùng264 originals; không nâng thành xác nhận private/category hoặc mask/image gain.

Kết quả đủ cơ sở ưu tiên mở rộng độ bao phủ với mapping đã khóa, thay vì chọn lại quantile/weight hoặc thêm decoder capacity. Bước kế tiếp vẫn là profile normal-only sáu category theo thứ tự đã ghi; cần kiểm identity/lưới/cache/parity/RSS/VRAM và số normal thực tế trước cấp cap. Sau profile mới commit timeout/cap/quality gates cho paired standard/mining và actual-F7 current/tail. Không launch nhánh mới chỉ vì R48 pass; không dùng điểm R48 để bỏ nhóm khó. Mask/image calibration, LR2/v6 replay và operating-point robustness vẫn là điều kiện riêng trước mọi quyết định phát hành.
