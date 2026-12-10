# Ước lượng bias residual theo từng ảnh

Đăng ký ngày04/12/2026 (Asia/Saigon) trong khi R37 đang chạy public, trước khi đọc quality. Đã biết normal metal R37 qua gate và variance kênh không đồng nhất; chưa biết kết quả anomaly. Đây là thiết kế tiếp theo có điều kiện, không thay primary R37 đang chạy.

[Protocol](../configs/experiments/modal/round12-robust-location-v1.json), cap mới3,30 USD. Chỉ chạy sau R37 đủ normal/numerical/control replay và public screen, app/receipt đã đóng; điều kiện quality R37 fail, hoặc nếu R37 pass thì actual-F7 R38 fail. Không tạo slot nếu không đủ điều kiện. SDK gross mới+cap+reserve2≤25.

## Cơ chế khác với đổi weight hoặc tăng decoder

Normal covariance cố định không bảo đảm khử được bias mới do ánh sáng của từng ảnh. Giả thuyết của dự án: phần biến đổi common-mode trong residual có thể được ước lượng robust từ phần lớn ảnh bình thường, trong khi lỗi nhỏ chỉ chiếm ít vùng.

Giữ nguyên alpha/variance từ48 normal của R37, teacher/weights R33. Chia grid chữ nhật thành8×8 cells không overlap theo integer boundaries; lấy mean residual từng cell rồi lower median của64 means theo kênh. Thay mean normal cố định bằng location của ảnh hiện tại. Không dùng GT, không chọn ROI theo điểm lỗi, không fit hệ số riêng theo ảnh test. P95 candidate lấy từ validation normal như cũ, sigma4/native/quarter không đổi.

Đối chứng R37 residual_z phải replay normal RMS≤1e−5/P95≤1e−6, public all/regular/shift≤1e−10 trước chấm GT candidate. Normal selected/audit mean candidate không quá3×fit-normal mean. Primary so R37 residual_z macro+0,01/worst≥−0,01; so cosine R33 cũng+0,01/worst≥−0,01; so balanced PCA mean macro≥0/worst≥−0,02; regular/shift macro không giảm ở mọi gate.

## Giới hạn đã biết trước

Unit fixture kiểm chứng phép trừ triệt tiêu channel-offset cộng đều ở **residual feature**, giữ một lỗi khu trú dưới nửa số cells, và cũng cho thấy fault cộng đều toàn ảnh sẽ bị triệt tiêu. Đây là hạn chế phân biệt nuisance/global fault, không được che bằng macro gain trên hai category. Ánh sáng RGB không nhất thiết là channel-offset; hiệu quả phải đo thực tế. Cell median không bảo đảm giữ lỗi trải rộng qua nhiều cells và chưa giải quyết ClassF1 hay mask calibration.

Đây là suy luận mới của dự án từ điểm yếu R36 và mô hình residual, không gọi là tái lập một bài báo. Chưa mở GPU/reservation ở thời điểm đăng ký; primary, số cell và mọi guard đã khóa trước khi chạy.

## Lỗi thư viện ở lượt đầu và recovery có giữ nguyên thuật toán

Lượt đầu dừng ở GPU fixture trước khi mở RGB fit/public: PyTorch không hỗ trợ `median(dim)` kèm indices khi deterministic mode bật. Hai normal worker có failed receipt; không coi đây là quality failure của phương án. Mã worker và helper đã launch được giữ nguyên, app đóng và mọi slot chưa chạy vẫn nằm trong ledger.

[Execution recovery](../configs/experiments/modal/round12-robust-location-stable-v1.json) dùng một study/envelope mới, cap3,30 USD: stable sort64 cell means rồi lấy phần tử `(N−1)//2`, đúng cùng lower-median statistic. Không đổi grid8×8, alpha, variance, normal/public gate hoặc tắt deterministic. Source mới phải qua GPU so NumPy trước ảnh normal. Giữ failed cost và reservation cũ, không retry slot cũ hoặc nâng chất lượng bằng một ngoại lệ tolerance.

## Kết quả hoàn tất

R39 stable-sort **FAIL cả ba quality gate**, thực thi hoàn tất264 ảnh. Gain so residual-distribution chỉ+0,005242, dưới mức0,01. Gate so cosine và PCA mean cũng fail; không chọn riêng category hoặc chuyển sang một weight khác.

| AU-PRO@0,05 | R37 distribution | Image-wise location | Cosine R33 | PCA mean |
|---|---:|---:|---:|---:|
| sheet_metal | 0,623184 | 0,628617 | **0,783667** | 0,701246 |
| wallplugs | 0,472627 | 0,477679 | 0,654032 | **0,707135** |
| Macro all | 0,547905 | 0,553148 | **0,718850** | 0,704190 |
| Macro regular | 0,554216 | 0,559905 | 0,731365 | **0,743442** |
| Macro shift | 0,547056 | 0,552057 | **0,717545** | 0,703580 |

![Robust location và diagnostic normal](figures/round12-robust-location-stable.png)

Metal/wall tăng0,005433/0,005052 so control distribution, nhưng vẫn giảm0,155050/0,176354 so cosine. Normal-shift pixel FPR giảm nhẹ: metal4,548%→4,400%; wall6,046%→5,886%, tại score≥1 đã chuẩn hóa. Vì vậy bias location là một thành phần có thể hiệu chỉnh trong rule đang đo, chưa đủ để khôi phục chất lượng anomaly. Không thể từ gain nhỏ này kết luận ánh sáng RGB là offset tuyến tính hoặc common-mode là nguyên nhân chính của toàn bộ failure.

Tất cả validation control maps/P95 và6 metric public control replay sai lệch0;8 normal replay maps của worker public cũng0. Kernel stable sort so NumPy max-abs2,98e−8, normal heldout/fit ratios gần1, cùng weights/backend/variance như R37,0 optimizer step. Source validator kiểm33 SHA và tái tính đủ gate. Giới hạn global fault bị triệt tiêu vẫn tồn tại theo unit counterexample, không được xem là đã xử lý.

## Chi phí và trạng thái cuối

| Lượt | Worker completed USD | Worker failed USD | Slot chưa chạy đã biết |
|---|---:|---:|---:|
| R37 scoring | 1,361326 | 0 | 0 |
| R39 median ban đầu | 0,000814 | 0,063319 | 6 |
| R39 stable-sort | 1,450591 | 0 | 0 |

Tổng worker active estimate**2,876049 USD**, đã gồm failure; không gồm controller/startup/build/storage/egress, không phải hóa đơn. Sáu slot không chạy của app median cũ được giữ nguyên trong ledger, phân loại known-unstarted,0 unresolved-started; không giả định mất receipt là đã miễn phí. Study cũ và recovery đều có owned-ID stopped proof, cuối lượt0 visible active MVI task. SDK account3 gross18,53146317 USD, tiếp tục giữ reserve2 dưới main cap25; meter có thể lag/revise.

[Kết quả](studies/modal/round12-robust-location-stable/result.json), [validation/summary](studies/modal/round12-robust-location-stable-summary.json), [closeout](studies/modal/round12-robust-location-stable/closeout.json), [failure giữ nguyên](studies/modal/round12-robust-location/status.json). Không thay production, không chấm mask/F1 hoặc nộp private. R38 actual-F7 không đủ điều kiện và không launch.

## Kiến trúc tiếp theo: tách input group và phân bổ gradient

Trong [decoder hiện tại](../scripts/modal_context_reconstruction.py), input của bottleneck là `(g0+g1)/2`, trong khi hai head phải reconstruct hai group riêng. Nếu đổi `g0+=delta, g1-=delta` thì input này không đổi. Đó là một hạn chế thông tin có thể kiểm chứng, **chưa chứng minh nó gây hồi quy thực tế**; giảm thông tin cũng có thể giúp chống identity mapping.

Một đối chứng kiến trúc khả thi giữ nguyên ma trận first projection `W[256,4096]` và bias, nhưng128 output đầu đọc g0,128 output sau đọc g1 rồi concat. Tổng tham số vẫn6.838.784, width256, cùng noisy bottleneck/dropout và hai output head. Nó giữ một phần tín hiệu khác biệt giữa group trước các MLP sau; compression256 vẫn còn. So với chỉ tăng width hoặc attention, operator này có thể được kiểm trên cùng teacher cache với chi phí nhỏ.

Thiết kế factorial2×2 dự kiến:

| Arm | Input routing | Training cosine gradient |
|---|---|---|
| Control | Mean hai group như R33 | Standard |
| Architecture control | Split projection128+128 | Standard |
| Loss control | Mean hai group | Hard-mining normal |
| Primary combination | Split projection128+128 | Hard-mining normal |

Cả bốn head cùng state initialization, original draw, dropout seed,500 steps và cosine inference; không đổi scoring sang L2. Hai mechanism arm giúp phân biệt routing, gradient allocation và tương tác của chúng. Trước main training cần GPU toy: hai routing trùng khi g0=g1, perturbation đối xứng bị sum route triệt tiêu, loss forward/gradient contract đúng, source/cache parity và full-cache memory gate. Fraction/schedule hard-mining, checkpoint selection/gates và cap phải đăng ký sau normal-only profile, trước train/public. Đây là đề xuất triển khai cụ thể, **chưa huấn luyện/chưa có accuracy/reservation**, không là winner rút ra từ bảng này.

Cập nhật05/12: thiết kế này đã được thực thi riêng trong [R40–R42](42-routing-gradient-factorial.md). Mining riêng tăng macro0,718850→0,756727; tổ hợp routing/mining0,757110 không qua gate lợi ích bổ sung so mining. Các đoạn thiết kế phía trên giữ nguyên trạng thái trước execution; report42 có đầy đủ receipt, chi phí và giới hạn.
