# R48: supplier và normal-tail calibration

Ngày 06/12/2026, Asia/Saigon. Hai category development đã dùng lại; không phải xác nhận private/category mới.

**Primary PASS** theo ba đối chiếu đã đăng ký trước execution. Tất cả điểm dưới đây là AU-PRO@0,05 ở native resolution, không phải SegF1/ClassF1.

Macro F7 cũ **0.703441** → mining-tail **0.754847**, delta **+0.051406**. Mining-tail cũng được kiểm với mining-current và PCA-tail, không chỉ đối chứng F7 cũ.

## Thiết kế và bằng chứng kiểm soát

[Protocol](../docs/23-calibration-and-category-expansion.md) khóa supplier PCA/mining x mapping current/tail. PCA là anchor64_s0 R34; mining là mean_hm seed0 R42, đã cố định trước các seed mới. Giữ B≥1, weight0,1, clip3, cùng ID/order/native GT/SHA và sampler2M negatives/seed0/512 thresholds của R47.

Current giữ nguyên float32 arithmetic s-1 trong đơn vị P95 lịch sử. Tail dùng (s-q95)/(q99-q95), fit riêng supplier trên cùng validation/good originals, native histogram65.536 bins/upper-edge. Không có teacher inference, optimizer, public RGB decode hoặc mask mới.

Protocol commit `6c83445` có trước launch. Cả hai normal gates phải qua trước public; cả hai current F7 ở cả hai category phải replay trước tail scoring. Local validator tính lại gate và kiểm source/ledger/owned-app closeout.

## Normal-only calibration

| Category | Supplier | Số original | Native pixels | q95 | q99 | q99-q95 |
|---|---|---:|---:|---:|---:|---:|
| sheet_metal | pca | 19 | 84750336 | 1.000000011 | 1.631912846 | 0.631912836 |
| sheet_metal | mining | 19 | 84750336 | 1.000000040 | 1.156355132 | 0.156355092 |
| wallplugs | pca | 33 | 165445632 | 0.999999973 | 1.372436057 | 0.372436084 |
| wallplugs | mining | 33 | 165445632 | 1.000000046 | 1.145447310 | 0.145447264 |

q95 gần1 kiểm việc khôi phục đơn vị score cũ. Tail width khác nhau xác nhận hai supplier có scale khác, không tự chứng minh đó là nguyên nhân duy nhất của F7 regression. Đây là thống kê pixel normal, không cam kết image-FPR1%.

## Kết quả factorial

| Category/subset | PCA current | Mining current | PCA tail | Mining tail, primary |
|---|---:|---:|---:|---:|
| sheet_metal/all | 0.688594 | 0.686697 | 0.686103 | 0.765397 |
| sheet_metal/regular | 0.695202 | 0.702671 | 0.691187 | 0.769225 |
| sheet_metal/shift | 0.686792 | 0.682819 | 0.684580 | 0.763795 |
| wallplugs/all | 0.718288 | 0.672848 | 0.720754 | 0.744297 |
| wallplugs/regular | 0.783154 | 0.754890 | 0.793781 | 0.791116 |
| wallplugs/shift | 0.718535 | 0.669280 | 0.718265 | 0.741598 |
| Macro/all | 0.703441 | 0.679772 | 0.703428 | 0.754847 |
| Macro/regular | 0.739178 | 0.728780 | 0.742484 | 0.780171 |
| Macro/shift | 0.702663 | 0.676050 | 0.701422 | 0.752697 |

| Đối chiếu mining-tail với | Delta macro all | Worst category | Delta regular | Delta shift | Gate |
|---|---:|---:|---:|---:|---|
| PCA current, primary | +0.051406 | +0.026009 | +0.040992 | +0.050034 | PASS |
| Mining current | +0.075075 | +0.071450 | +0.051390 | +0.076647 | PASS |
| PCA tail | +0.051419 | +0.023544 | +0.037687 | +0.051274 | PASS |

Cả12 current-control metrics all/regular/shift replay với max absolute error **0**; current controls cũng được tính lại trong lượt scoring. Primary không đổi theo best arm.

Factorial interaction macro (diagnostic, không phải gate): all +0.075088, regular +0.048084, shift +0.077888.

![R48 supplier và mapping](figures/round15-tail-calibration.png)

Trong policy và hai category này, chỉ đổi mapping normal-tail đã khôi phục được ích lợi của mining mà không đổi weights, B-support hoặc boost cap. PCA-tail macro gần bằng PCA-current, trong khi mining-tail tăng mạnh so mining-current: gain không chỉ là hiệu ứng scale chung cho mọi supplier. Đây là bằng chứng về calibration của phép ghép đã khóa, chưa chứng minh xử lý được nuisance ánh sáng hoặc transfer ngoài tập này.

Không mọi ô subset đều thắng PCA-tail: wallplugs/regular mining-tail0,791116 thấp hơn PCA-tail0,793781. Gate regular/shift được khóa ở macro; không đổi nó thành tuyên bố thắng từng category/subset. Bonus-active support hầu như giữ nguyên vì cả hai q95 gần1; khác biệt chủ yếu nằm ở magnitude/clipping, không phải mở thêm vùng B-support.

## Tài nguyên và trạng thái cuối

Account3, cap mới **0.50 USD**, held timeout reservations **0.335345 USD**. Worker-active estimate completed **0.047745 USD**, failed **0.000000 USD**. Không gồm controller/startup/build/storage/egress và không phải hóa đơn; không lấy hiệu meter làm phí study.

SDK gross cuối **21.51265986 USD**, giữ reserve2/main cap25. Owned app đã stopped,0 visible active MVI task,0 unresolved started reservation. Không sửa hoặc xóa ledger/gate cũ.

Launch ban đầu bị auto-review chặn trước process vì thiếu xác nhận cụ thể cho billable Modal execution. Người dùng sau đó phê duyệt rõ CPU R48 tối đa0,50 USD; chỉ sau phê duyệt mới launch. Mã/config được tải lên workspace Modal đã dùng; cache/data vẫn ở private volume.

## Kiểm thử và giới hạn

494 CPU tests PASS (`pytest --ignore=tests/models -q`),75 checks liên quan calibration/seed/AU-PRO/thresholds PASS, Ruff mã mới PASS. Python cũ mất interpreter; runtime embedded chính thức được đặt trong artifacts bị Git bỏ qua, dùng lại packages hiện có. Toàn suite có5 model-module collection errors do Torch c10.dll/dependency trên máy này; không ghi CPU pass thành toàn suite/Torch pass. Production diff so e067270 được kiểm riêng.

AU-PRO tăng chưa chứng minh operating point tốt hơn. Không có mask/F1/private/top100 gain mới; v6 production giữ nguyên, rice M02 vẫn FAIL và cache LR2/v6 chưa khôi phục. Mở rộng can→fabric→fruit_jelly→rice→vial→walnuts vẫn cần normal-only profile và contract/cap riêng; không chọn quantile/weight/seed lại từ các điểm này.

[Result và gates](studies/modal/round15-tail-calibration/result.json), [validator summary](studies/modal/round15-summary.json), [budget ledger](studies/modal/round15-tail-calibration/budget-ledger.json).
