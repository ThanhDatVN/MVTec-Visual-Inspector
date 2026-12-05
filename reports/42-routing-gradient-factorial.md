# Routing theo group và phân bổ gradient cosine

Hard-mining riêng cải thiện macro AU-PRO **0,718850→0,756727**, trên cả hai category. Tổ hợp routing/mining đạt0,757110 nhưng **FAIL** gate lợi ích bổ sung so mining riêng; conditional F7 không mở. Full normal cache và train500 bước đã được kiểm thực tế, control cũ tái tạo sai lệch0. Calibration/mask và khả năng chuyển sang private vẫn chưa được xác nhận.

Thực thi ngày 05/12/2026 (Asia/Saigon), tiếp nối [thiết kế trong report41](41-robust-image-location.md). R40 kiểm full-cache normal; R41 huấn luyện bốn head; R42 chấm đối chứng factorial trên hai category development đã dùng lại. Protocol và mã đã khóa trước từng lượt; R41/R42 cùng conditional R43 đã đăng ký trước main training. Đây là nghiên cứu một seed trên `sheet_metal`/`wallplugs`, chưa xác nhận điểm private hoặc top100.

## Giả thuyết và phép so sánh đã khóa

Input cũ lấy `(g0+g1)/2` trước projection. Một perturbation `g0+=delta, g1-=delta` bị triệt tiêu ở input này. Routing mới giữ đúng ma trận `W[256,4096]` và bias: 128 hàng đầu đọc g0, 128 hàng sau đọc g1, rồi concat. Operator có thể giữ một phần thông tin khác biệt giữa group, nhưng vẫn nén xuống256 và không bảo đảm cải thiện phát hiện lỗi.

| Arm | Routing | Gradient khi train | Vai trò |
|---|---|---|---|
| `mean_std` | Mean trước projection | Cosine chuẩn | Control ghép cặp, đối chiếu checkpoint R33 |
| `split_std` | Projection128+128 | Cosine chuẩn | Cô lập thay đổi routing |
| `mean_hm` | Mean trước projection | Giảm gradient token dễ | Cô lập thay đổi gradient |
| `split_hm` | Projection128+128 | Giảm gradient token dễ | **Primary đăng ký trước** |

Cả bốn có **6.838.784 tham số**, cùng state khởi tạo, noisy bottleneck/dropout, draw ảnh gốc và dropout seed theo bước, AdamW/LR/clip,500 optimizer steps/head. Teacher7B và các layer9/17/25/33, hai target group, native grid chữ nhật, cosine inference/sigma4/quarter giữ như R33. Không thêm attention hoặc tăng width.

[Dinomaly §3.4](https://arxiv.org/html/2405.14325v5#S3.SS4) là cơ sở cho việc giảm gradient token dễ còn0,1. **Fraction cố định80% từ bước1 là lựa chọn của dự án**, không gọi là hyperparameter tái lập bài. Mỗi group/ảnh chọn đúng `floor(0.8*N)` token có cosine error thấp nhất; stable sort xử lý tie theo thứ tự token. Với `q=p.detach()+(p-p.detach())*w`, forward global-cosine giữ nguyên còn gradient prediction token dễ nhân0,1. Đây không phải bỏ token hoặc chuyển inference sang weighted score.

48 ảnh fit,8 selection,8 audit giữ nguyên vai trò R33; checkpoint riêng mỗi arm chọn theo **standard global cosine** thấp nhất trên selection8 tại100/200/300/400/500. Audit chỉ mở sau khi mọi checkpoint đã chọn và lưu/hash. Validation/P95 và public nằm ở stage riêng.

Protocol: [R40 smoke](../configs/experiments/modal/round13-cache-smoke-v1.json), [R41 fit](../configs/experiments/modal/round13-four-head-fit-v1.json), [R42 screen](../configs/experiments/modal/round13-four-head-screen-v1.json), [R43 có điều kiện](../configs/experiments/modal/round13-conditional-fusion-v1.json).

Primary phải qua **cả năm gate**: so control ghép cặp và cosine R33 macro+0,01/worst category≥−0,01; so PCA mean50/50 macro≥0/worst≥−0,02; so từng mechanism arm macro+0,003/worst≥−0,01. Regular/shift macro không giảm ở mọi gate. Không thay primary bằng arm phụ sau khi xem điểm. Chỉ khi toàn bộ gate qua mới mở R43 thay supplier trong actual-F7 với công thức đã khóa.

## R40: full-cache đo thực tế

Cache56 originals fit+selection ở CPU F32 unpinned, giữ stride; không ghi feature thô lên volume. Mọi original đều có RGB/backend/checkpoint identity, shape/stride/hash và CUDA→CPU→CUDA bit equality. Audit8 nằm ngoài prefill.

| Phép đo | sheet_metal | wallplugs |
|---|---:|---:|
| Target cache GiB | 29,777 | 33,469 |
| Host RSS peak profile GiB | 35,771 | 39,461 |
| GPU peak profile GiB | 17,381 | 17,930 |
| Fill cache giây | 112,202 | 115,634 |
| Một bước cập nhật đủ4 head, giây (3 lần đo) | 0,162–0,163 | 0,167–0,174 |
| Selection8 đủ4 head, giây | 0,756 | 0,811 |

GPU fixture xác nhận loss forward và prediction-gradient error0 so công thức chuẩn, tie/count đúng; routing trùng khi g0=g1. Perturbation đối xứng làm mean projection đổi4,44e−16 nhưng split đổi0,29755. Trên feature thực, old pointwise/fresh teacher và new mean/cache cho loss, gradient và một AdamW update **đều sai lệch0**. Các temporary profile weights bị bỏ, không dùng làm initialization main.

Timeout tính từ số đo là360s, cấp600s/category, soft stop45s trước hard timeout, retry0. Host RSS≤56GiB/VRAM≤60GiB là guard trước và trong train. Đây là xác minh full-cache thực, thay cho dự phóng từ một ảnh ở R34.

## R41: tám head đã train và audit

Tất cả chạy đủ500 steps và chọn checkpoint500 bằng normal selection. Selected/initial loss ratio0,0916–0,0957; audit loss0,09196–0,09427; minimum group spatial-std ratio0,6468–0,7608. Cả tám qua gate học/noncollapse đã giữ từ R33. Những số này chứng minh vận hành và reconstruction normal, chưa chứng minh anomaly quality.

Main fit mất **228,997s/279,574s** cho metal/wall, gồm cache fill, bốn head và audit. Host RSS peak35,813/39,504GiB, GPU17,380/17,930GiB. Teacher chỉ cần56 cached+8 audit=64 lượt thay516 lượt ở R33. Trọng số selected control `mean_std` có max-abs difference **0** với R33 ở cả hai category; selection loss của control ở cả năm checkpoint cũng sai lệch0. Số lần mỗi original xuất hiện trong500 bước bằng đối chứng cũ.

Đây là cải thiện hiệu quả tính toán đã kiểm chứng. R33 train hai head khác loại, R41 train bốn head, nên không dùng tỷ số thời gian giữa hai study làm tốc độ tăng trên cùng workload. Cache hiện chỉ sống trong RAM của một worker/lượt, chưa tái dùng qua nhiều app; không giả định feature volume tồn tại cho lượt sau.

## R42: kết quả quality và quyết định

**Primary FAIL gate bổ sung so hard-mining riêng**, dù cải thiện rõ so control cũ và qua bốn gate còn lại. R42 hoàn tất đủ264 ảnh, không có worker lỗi. Conditional actual-F7 R43 không được launch hoặc cấp reservation; không đổi sang arm phụ sau khi xem điểm.

| AU-PRO@0,05 | Mean/standard | Split/standard | Mean/hard-mining | Split/hard-mining primary | PCA mean R35 |
|---|---:|---:|---:|---:|---:|
| sheet_metal | 0,783667 | 0,783196 | 0,810871 | 0,810935 | 0,701246 |
| wallplugs | 0,654032 | 0,656760 | 0,702584 | 0,703285 | 0,707135 |
| Macro all | 0,718850 | 0,719978 | 0,756727 | 0,757110 | 0,704190 |
| Macro regular | 0,731365 | 0,732340 | 0,780087 | 0,780334 | 0,743442 |
| Macro shift | 0,717545 | 0,718641 | 0,753680 | 0,754011 | 0,703580 |

| Primary so với | Macro delta all | Worst-category delta all | Regular/shift macro | Gate |
|---|---:|---:|---|---|
| Control ghép cặp | +0,038260 | +0,027268 | Cùng tăng | PASS |
| Frozen cosine R33 | +0,038260 | +0,027268 | Cùng tăng | PASS |
| PCA mean50/50 | +0,052920 | −0,003849 | Cùng tăng | PASS |
| Routing riêng `split_std` | +0,037132 | +0,027739 | Cùng tăng | PASS |
| Mining riêng `mean_hm` | **+0,000383**, cần≥0,003 | +0,000064 | Cùng tăng | **FAIL** |

![Normal learning, anomaly quality và false positive](figures/round13-routing-gradient.png)

Control mới và frozen cosine cũ có đủ6 public metric sai lệch0. Trước public,52 validation control maps và P95 replay sai lệch0; public worker replay hai normal images/category cho cả4 arm cũng0. Cùng weights/backend/ID/order và native GT; không chấm mask, chọn threshold hoặc sửa policy theo GT.

## Phân tích cơ chế và điểm yếu còn lại

**Hard-mining tạo phần lớn gain ở cấu hình này.** Mean/hard-mining so mean/standard tăng metal+0,027204, wall+0,048551; macro+0,037878, regular+0,048721 và shift+0,036135. Trong khi đó routing riêng chỉ tăng macro+0,001128, còn giảm nhẹ metal−0,000471. Kết hợp thêm routing vào mining chỉ tăng metal+0,000064/wall+0,000702. Một GPU fixture chứng minh split giữ được tín hiệu đối xứng không có nghĩa hạn chế mean-input là nguyên nhân chi phối quality thực tế.

Contrast tương tác `split_hm−split_std−mean_hm+mean_std` là metal+0,000535, wall−0,002025, macro−0,000745. Hai category dùng lại/seed0 không đủ để tuyên bố tính cộng hưởng hay hiệu quả nhân quả tổng quát. Mức tăng nhỏ của tổ hợp không đạt bằng chứng bổ sung đã yêu cầu trước khi chạy.

**Recall tăng đi cùng false positive ở operating point đang đo.** Tại normalized score≥1, wall anomalous-regular positive-pixel recall tăng74,34%→83,03% với mining riêng; anomalous-shift78,82%→85,77%. Nhưng normal-shift pixel FPR tăng8,00%→11,17%; metal5,43%→5,91%. Vì vậy hard-mining hứa hẹn cho xếp hạng AU-PRO nhưng chưa giải quyết calibration, ClassF1 hoặc normal-image false alarms. Đây là diagnostic cố định có dùng GT để phân tích, không phải recall tại cùng FPR hoặc mask triển khai.

Loss normal giữa các arm rất gần nhau, trong khi quality khác rõ. Không dùng loss thấp nhất để chọn routing hoặc kéo dài training. Mining có thể phân bổ lại năng lực reconstruction, nhưng kết quả này chưa cô lập token nào/loại lỗi nào gây gain; cũng chưa đo biến thiên seed. Wall vẫn thấp hơn PCA mean0,004551 với mining riêng và0,003849 với tổ hợp, đặc biệt regular0,7447 so PCA mean0,7967. Không ghép winner riêng theo category để che điểm yếu đó.

## Kiểm toán và chi phí cuối

| Stage | Cap USD | Worker completed USD | Worker failed USD |
|---|---:|---:|---:|
| R40 full-cache smoke | 1,00 | 0,422809 | 0 |
| R41 four-head fit | 1,90 | 0,705295 | 0 |
| R42 public screen | 2,80 | 1,388797 | 0 |

Tổng **2,516901 USD worker active estimate**, không gồm controller/startup/build/storage/egress và không phải hóa đơn. Account3 SDK gross lúc closeout **21,22156836 USD**, giữ reserve2 dưới main cap25; meter có thể lag/revise. Mỗi study đã có owned-ID stopped proof,0 visible active task,0 unresolved started reservation,0 known-unstarted worker slot. R43 cap0,25 chỉ là đăng ký có điều kiện, không cộng vào exposure đã launch.

[Validator/summary](studies/modal/round13-summary.json) kiểm33/34/36 source SHA, full-cache parity, fit exposure, historical state/loss, inference provenance, tính lại cả năm gate và contrast. [Kết quả R42](studies/modal/round13-four-head-screen/result.json), [closeout](studies/modal/round13-four-head-screen/closeout.json). Ruff toàn bộ mã R13 qua;10 test local về numeric checks/quyết định gate/license guard qua; Torch fixture và train được kiểm thực tế trên H100, không tuyên bố chạy Torch local. Chỉ commit metadata và figure metric, không weights/feature/map/dataset pixels. Production diff so6108496 rỗng; rice M02 gate lịch sử vẫn FAIL, v6/LR2 cache chưa khôi phục. Không có private upload hoặc bằng chứng top100 mới.

## Hướng phát triển tiếp từ kết quả này

1. **Xác nhận mining riêng trước khi thêm kiến trúc.** Đăng ký một study mới với `mean_hm` là candidate, control `mean_std`, cùng hyperparameter80%/0,1/500 steps đã chạy, không quét fraction. Ghép cặp seed1/2 với seed0 hiện tại để báo độ ổn định và worst-category, rồi screen các category chưa dùng trong ablation decoder này theo thứ tự khóa trước. Các nhóm đó vẫn từng được dùng ở nghiên cứu AD2 trước, không gọi là held-out độc lập của toàn dự án. Chưa có cap/reservation/launch cho follow-up này.
2. **Chỉ sau xác nhận mới kiểm tác dụng trong actual-F7 bằng protocol mới.** R43 hiện tại chỉ cho phép primary `split_hm` đã pass mọi gate; không được tái sử dụng nó cho `mean_hm`. Phép mới cần replay F7 cũ, giữ boost0,1/clip3/B≥1 và kiểm worst-category/regular/shift như R36, không suy từ standalone gain ra F7 gain.
3. **Nếu wall vẫn yếu, cô lập feature supplier.** Đối chứng hai group hiện tại với hai target late-layer38/39, giữ mean/standard decoder và mọi role/step/initialization để tách representation khỏi gradient; có PCA cùng feature/ảnh làm mốc. Chỉ kết hợp lại với mining sau khi đo riêng. Đây là thiết kế mới dựa trên R34 và R42, chưa có training hoặc quality; không tăng width/attention cùng lúc.
4. **Tách calibration/mask khỏi ranking.** Giữ scorer khi kiểm nhánh full-frame và mask gating, với normal original ngoài fit của mọi supplier cùng guard anomaly recall; không hạ ngưỡng hoặc chọn morphology theo public vừa chấm. FPR pixel tăng ở đây là lý do cần phép thử riêng, chưa chứng minh một classifier mới sẽ chữa được.

Cập nhật05/12: [R44–R47](43-hard-mining-seed-replication.md) đã thực hiện follow-up mining riêng: cả hai seed mới và pool qua gate, nhưng actual-F7 supplier replacement fail. Report43 giữ số liệu, cross-account replay, chi phí và phép cô lập bonus calibration được đề xuất tiếp; các thiết kế trên giữ nguyên lịch sử trước execution.
