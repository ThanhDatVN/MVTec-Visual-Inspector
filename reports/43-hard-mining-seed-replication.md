# Kiểm chứng hard-mining riêng qua seed mới

**R46 PASS**: trên hai seed mới, macro AU-PRO control0,717473→mining0,753323; cả hai category và regular/shift cùng tăng. **R47 actual-F7 FAIL**: thay supplier bằng mining seed0 làm macro0,703441→0,679772. Hard-mining có gain thành phần lặp lại được, chưa là thay thế tốt cho nguồn PCA trong policy ghép hiện tại.

Đăng ký ngày05/12/2026 (Asia/Saigon), sau khi biết [R42](42-routing-gradient-factorial.md) cho mining riêng macro0,756727 so control0,718850 và tổ hợp fail gate lợi ích bổ sung. Mục tiêu mới là kiểm độ ổn định training của **mean/hard-mining**, không tiếp tục chọn routing hoặc fraction từ public. Kết quả seed0 đã biết là dữ liệu phát triển, không tính như xác nhận độc lập.

## Thiết kế khóa trước execution

Hai seed mới1/2, mỗi seed ghép `mean_std` với `mean_hm`, cùng initialization, sampler thứ tự original và dropout theo bước. Seed thay đổi initialization, thứ tự original và dropout; giữ nguyên48 fit/8 selection/8 audit originals R33. Phép thử đo biến thiên training, **không** đo bất định chọn tập64 normal hoặc transfer category. Bốn head mới cùng6.838.784 tham số, width256, layer9/17/25/33,500 bước/AdamW/LR/warmup/clip như R41. Easy fraction80%, gradient0,1 cố định từ bước1, stable ties; scoring cosine/sigma4/native/quarter và own validation normal P95 không đổi.

Checkpoint riêng từng arm chọn bằng standard global cosine trên selection8 tại100/200/300/400/500. Chỉ sau khi tất cả selected states được lưu/hash mới mở audit8. Gate learning ratio≤0,6, audit loss≤0,6, spatial-std ratio≥0,05, host RSS≤56GiB và GPU≤60GiB. Full cache56 giữ bit/stride/hash, so từng record R40 khi đổi account; không persist feature thô.

Public stage có thêm hai head seed0 đã khóa để replay **cả control và mining R42**. Raw normal maps/P95 phải replay trước public, hai normal originals/arm/category phải replay trước decode public. Chỉ sau replay metric seed0 all/regular/shift≤1e−10 ở cả hai category mới chấm GT của seed1/2. Cùng264 ID/order/native GT, không đổi mask hoặc chọn threshold.

Primary là lợi ích mining trên **cả hai seed mới**: từng seed macro≥+0,01, worst category≥−0,01, regular/shift macro≥0 so control ghép cặp. Từng seed còn phải qua safeguard so PCA mean R35: macro≥0, worst≥−0,02 và regular/shift macro≥0. Trung bình ghép cặp **chỉ seed1/2** cần macro≥+0,02 với các safeguard cũ. Không dùng seed0 bù seed mới fail, không chọn best seed, không thay fraction. Báo riêng cả3 seed và normal-shift pixel FPR/recall như diagnostic, không suy ra SegF1/ClassF1.

## Tài nguyên và các stage

| Stage | Account | Cap USD | Điều kiện |
|---|---:|---:|---|
| R44 CPU warm | 4 | 0,40 | 624 public-only files từ local SHA manifest, pinned public7B checkpoint; không GPU/decode ảnh |
| R45 paired-seed fit | 4 | 1,90 | R44 completed/stopped/source-audited; hai GPU worker600s, preflight120s, retry0 |
| R46 six-head screen | 4 | 3,20 | Mọi learning/audit/cache gate R45 qua; normal300s/public600s/replay600s/score900s mỗi category, retry0 |
| R47 actual-F7 có điều kiện | 3 | 0,25 | Chỉ sau toàn bộ R46 gate qua và app đóng; một supplier mining seed0 cố định, không chọn seed theo điểm |

Mỗi lượt có SDK gross mới+cap+reserve2≤main cap25, controller/worker slots giữ trước launch. Source account3 chỉ xuất tối đa600MB weights+normal maps đã đóng, egress cap0,05 USD theo live rate; giữ toàn bộ ledgers/gate cũ. Account4 warm tải checkpoint public pinned revision/SHA và hash public dataset, không chuyển token hoặc private split. Dữ liệu/weights/maps chỉ ở private artifacts/volumes; repo chỉ metadata/metric figure.

Trước main fit, timeout bound được ghi rõ cho workload hai seed: lấy R40 four-head-step nhân2 để dự phòng hai lượt CPU→GPU theo sampler khác nhau; công thức normal-only cho480s, cấp600s. Đây là bound bảo thủ từ profile cũ, không gọi là phép đo two-seed mới. Không đổi learning/quality gate hoặc cap. Bốn unit test kiểm seed0 không tham gia pool, pooled gain không che failed seed, macro không che worst-category và safeguard PCA bắt buộc.

Nếu primary R46 qua, R47 dùng đúng `B+0.1*clip(mean_hm_seed0/P95-1,0,3)*(B>=1)`, replay F7 cũ trong R20 order≤1e−10 trước chấm candidate. Gate macro+0,01, worst≥−0,01, regular/shift≥0. Đây là protocol mới, không tái kích hoạt R43 cũ. Nếu fail bất kỳ điều kiện thì không reservation/launch R47. Không promotion/private tự động. Hai category public đã dùng nhiều lần, chưa xác nhận top100.

## R44 hoàn tất: chuyển sang account4

Đã chuyển420.052.020 byte seed0 weights/normal-map references từ account3 đã đóng; source file SHA và marker được kiểm trước upload. Public-only archive1.161.717.760 byte gồm624 file từ local, từng file khớp manifest; không decode ảnh ở stage chuẩn bị. Account4 tải checkpoint public26.864.183.416 byte cùng revision/SHA R33/R42, không chuyển token. Phí blob egress ước tính theo live rate khoảng0,01565 USD, dưới envelope0,05; không coi là hóa đơn.

CPU preparation100,753s, worker active estimate0,008877 USD, không gồm image build/controller/storage/egress. SDK account4 gross lúc closeout0,99686598 USD; app stopped/0 visible task,0 unresolved started reservation. [R44 result](studies/modal/round14-warm/result.json), [asset metadata](studies/modal/round14-assets/transfer.json). Đường dẫn checkpoint nội bộ của Modal được ánh xạ sang mount `/cache` ở downstream payload; giữ nguyên bytes/SHA và preflight hash lại toàn bộ checkpoint trước GPU.

## R45 hoàn tất: hai seed ghép cặp

Cả tám head mới ở hai category qua normal/audit gate, đủ500 optimizer steps/head và cùng chọn step500. Hai seed dùng sampler khác nhau nhưng control/mining trong từng seed dùng đúng cùng draw, initialization và dropout; mỗi original xuất hiện10 hoặc11 lần, tổng500. Selected/initial loss ratios0,0912–0,0959; audit loss0,09252–0,09507; minimum group spatial-std ratio0,6465–0,7750. Đây là reconstruction normal, chưa kết luận anomaly quality.

| Phép đo R45 | sheet_metal | wallplugs |
|---|---:|---:|
| Fit worker giây, gồm load/cache/train/audit | 245,191 | 312,366 |
| Host RSS peak GiB | 35,907 | 39,603 |
| GPU peak GiB | 17,248 | 17,783 |
| Full56 cache records so R40 | Khớp toàn bộ | Khớp toàn bộ |

Preflight hash lại checkpoint/data/reference mất88,516s. Tổng worker active estimate R45 **0,780821 USD**, failed0; app stopped/0 task,0 missing started receipt. SDK gross account4 lúc closeout2,33943206 USD, không lấy hiệu hai snapshot làm phí riêng study. [R45 result](studies/modal/round14-seed-fit/result.json), [validator](studies/modal/round14-summary.json). Mọi weights đã khóa trước validation/public của R46.

## R46: mining riêng lặp lại được qua cả hai seed mới

**PASS cả năm gate**: từng seed qua paired-control và PCA-mean safeguard; pool chỉ seed1/2 qua mức+0,02. Không dùng seed0 để bù. Cả264 original đã chấm đủ, mọi worker hoàn tất không lỗi. Đây là xác nhận độ ổn định training trong hai category/normal roles cố định đã dùng lại, không là held-out category/private confirmation.

| Seed | Control metal | Mining metal | Control wall | Mining wall | Macro control | Macro mining | Delta macro |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0, đã biết/replay | 0,783667 | 0,810871 | 0,654032 | 0,702584 | 0,718850 | 0,756727 | +0,037878 |
| **1, mới** | 0,783516 | 0,806452 | 0,645412 | 0,696179 | 0,714464 | 0,751315 | **+0,036851** |
| **2, mới** | 0,784582 | 0,809011 | 0,656381 | 0,701651 | 0,720482 | 0,755331 | **+0,034850** |
| **Pool chỉ1/2** | 0,784049 | 0,807731 | 0,650896 | 0,698915 | **0,717473** | **0,753323** | **+0,035850** |

Pool mới tăng metal+0,023682/wall+0,048019; macro regular+0,046591, shift+0,033964. Từng seed có gain ở cả hai category và regular/shift. Mining wall vẫn dưới PCA mean R35: seed1−0,010956, seed2−0,005484, trong guard−0,02. Không tuyên bố đã vượt mọi component trên từng category hoặc chọn seed/category thắng để thay bảng này.

Account4 replay **104 raw normal arrays** của hai head seed0,4 P95 và12 public AU-PRO all/regular/shift sai lệch0. Chỉ sau global replay barrier mới decode GT để chấm bốn head mới. Public worker còn replay4 normal originals ×6 head trước public. Vì vậy gain mới không đến từ đổi teacher checkpoint/backend, transport precision hoặc control metric bị drift.

**Calibration vẫn yếu trên cả hai seed mới.** Trung bình diagnostic wall normal-shift pixel FPR tại score≥1 tăng8,05%→11,10%; anomalous-regular pixel recall74,95%→82,57%, anomalous-shift79,11%→85,76%. Metal normal-shift FPR5,51%→5,92%. Đây là operating point cố định sau normal P95, không phải recall tại cùng FPR, SegF1/ClassF1 hoặc population image-FPR. Gain AU-PRO không bảo đảm một ngưỡng triển khai tốt hơn.

Spatial variation của normalized prediction trên normal audit cũng lớn hơn ở mining: metal khoảng0,71–0,72 so standard0,65, wall0,77–0,78 so0,69–0,70. Điều này phù hợp với việc gradient allocation thay reconstruction khác nhau; chưa chứng minh token/loại lỗi nào tạo gain hoặc đã xử lý nuisance ánh sáng. Forward global-cosine không đổi, nhưng gradient token dễ được giảm nên quỹ đạo tối ưu và checkpoint khác nhau. Không chọn thêm fraction hoặc tăng width từ các điểm vừa đọc.

[R46 result/gates](studies/modal/round14-seed-screen/result.json). Worker active estimate **1,347231 USD**, failed0, không missing receipt. Chỉ sau đóng app và source audit mới được kích hoạt R47 với checkpoint seed0 đã chọn trước khi đọc hai seed mới.

## R47: gain thành phần không chuyển sang actual-F7

R47 được kích hoạt sau khi R46 qua đủ gate, source audit và owned-app closeout. Seed0 là checkpoint đã chọn **trước** kết quả seed1/2, không phải best-seed selection sau public. Công thức giữ `B+0.1*clip(mining/P95-1,0,3)*(B>=1)`, cùng R20 order/native GT. Sáu control metric F7 replay sai lệch0 trước mở candidate arrays. Không có teacher inference hoặc optimizer step mới.

| AU-PRO@0,05 actual-F7 | PCA supplier cũ | Mining seed0 | Delta |
|---|---:|---:|---:|
| sheet_metal | 0,688594 | 0,686697 | −0,001897 |
| wallplugs | 0,718288 | 0,672848 | **−0,045440** |
| Macro all | 0,703441 | 0,679772 | **−0,023669** |
| Macro regular | 0,739178 | 0,728780 | −0,010398 |
| Macro shift | 0,702663 | 0,676050 | −0,026614 |

Primary **FAIL** macro, worst-category và regular/shift safeguards. Không promote scorer này hoặc chuyển seed khác/ensemble sau khi xem điểm. Lượt thử mới không biến primary factorial R42 hay conditional R43 cũ thành pass.

Chẩn đoán trên quarter grid, không dùng GT để chọn lại policy:

| Support/boost, % toàn bộ quarter pixels | Metal | Wall |
|---|---:|---:|
| B≥1, đủ điều kiện nhận bonus | 11,86% | 21,37% |
| Bonus PCA cũ active | 5,23% | 7,51% |
| Bonus mining active | 3,42% | 5,36% |
| Bonus giảm sau thay supplier | 4,96% | 6,99% |
| Bonus tăng sau thay supplier | 1,14% | 1,82% |

Chuẩn hóa riêng từng supplier bằng P95 normal không bảo đảm hai loại score có cùng tail/magnitude hữu ích cho boost. Phần lớn vị trí đổi bonus ở đây bị giảm, dù standalone ranking của mining cao hơn. Đây là bằng chứng policy replacement không chuyển đủ gain; **chưa cô lập calibration, tương quan với B hay loại lỗi bị mất là nguyên nhân chính**. Bonus giảm không đồng nghĩa mọi vị trí đó là GT dương. Không tăng weight hoặc đổi B-support dựa trên kết quả này.

[R47 result](studies/modal/round14-fusion/result.json). Hình dưới tách gain training-seed khỏi quality của actual-F7.

![Paired seeds và actual-F7](figures/round14-seed-replication.png)

## Chi phí và kiểm toán cuối

| Stage | Worker completed USD | Worker failed USD | Kết luận |
|---|---:|---:|---|
| R44 CPU warm | 0,008877 | 0 | PASS |
| R45 paired-seed fit | 0,780821 | 0 | PASS normal/audit |
| R46 six-head screen | 1,347231 | 0 | PASS cả5 quality gate |
| R47 fixed-seed actual-F7 | 0,022108 | 0 | FAIL quality, execution hoàn tất |

Tổng **2,159037 USD worker active estimate**, không gồm controller/startup/build/storage/egress, không phải hóa đơn. Blob egress account3 khoảng0,015648 USD là ước tính riêng, không cộng như phí đã xác nhận. SDK gross cuối account4 **3,27957052 USD**, account3 **21,09161466 USD**; từng account giữ reserve2/main cap25. Meter có thể lag/revise; không tính phí study bằng hiệu hai snapshot.

Mọi app có owned-ID stopped proof và0 visible active MVI task; không có unresolved started reservation hoặc worker slot thiếu receipt. [Validator/summary](studies/modal/round14-summary.json) kiểm39/39/42/34 source SHA, warm/data identities, full-cache bit/stride/hash, pairing/exposures, normal/P95/public replays và tính lại cả R46/R47 gates. Ruff toàn bộ mã mới qua,14 local tests về gate/numeric/license qua; CUDA fixture và500-step train được kiểm thực trên H100, không chạy Torch local. PNG đã xem và SVG parse hợp lệ, chỉ figure metric được commit.

Production diff so6108496 vẫn rỗng; rice M02 gate lịch sử vẫn FAIL, cache v6/LR2 chưa khôi phục. Không chấm mask/F1 hoặc nộp private; gain hai-category không xác nhận thứ hạng top100. R43 cũ giữ trạng thái unlaunched; R47 là study có điều kiện mới đã hoàn tất, không hồi tố quyết định R42.

## Hướng tiếp theo, chưa cấp reservation

1. **Cô lập calibration của bonus bằng phép2×2 CPU trên cache.** Hai supplier PCA/mining, mỗi supplier có mapping hiện tại `s/q95−1` và một mapping tail normal cố định `(s−q95)/(q99−q95)`. q95/q99 chỉ lấy từ cùng validation normals/native histogram, phải finite và q99>q95; B≥1, weight0,1 và clip3 giữ nguyên. Replay cả F7 PCA cũ và F7 mining vừa fail trước metric mới. PCA-tail là đối chứng bắt buộc để phân biệt gain của calibration với gain supplier; không chỉ so candidate với một control đã yếu. Gate/cap và primary phải đăng ký riêng trước execution, không quét quantile/weight theo public. Đây là giả thuyết cần kiểm, chưa có score hoặc launch; cũng không bảo đảm sửa được wallplugs.
2. **Mở rộng mining riêng theo thứ tự category đã khóa, sau normal-only profile.** Sáu nhóm chưa dùng trong ablation decoder là can/fabric/fruit_jelly/rice/vial/walnuts; vẫn từng được dùng ở nghiên cứu AD2 khác. Cần profile native geometry/VRAM/full56-cache của từng nhóm, rồi mới cấp timeout/cap. Không suy RAM39,6GiB của wall cho mọi nhóm, không gọi sáu nhóm này là held-out của toàn dự án. Giữ paired standard/mining và same normal roles; không chọn lại seed/fraction theo category.
3. **Giải quyết mask/image calibration bằng protocol riêng.** Pixel FPR tăng lặp lại qua các seed, nên chưa coi AU-PRO gain là ClassF1/SegF1 gain. Nhánh full-frame và mask gating phải dùng normal ngoài fit của mọi supplier, cùng anomaly-recall safeguard; không lặp lại simple threshold gate đã fail hoặc chọn morphology từ public này. Late38/39 feature ablation trong report42 vẫn là hướng cô lập representation nếu wall tiếp tục yếu, không thay đồng thời objective/width/attention.
