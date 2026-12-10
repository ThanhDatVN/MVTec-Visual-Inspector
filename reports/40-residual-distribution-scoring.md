# Residual có hiệu chuẩn biên độ và mô hình normal

Đăng ký ngày04/12/2026, Asia/Saigon, sau R34–R36. Giữ nguyên weights pointwise R33, feature9/17/25/33 và native geometry. Thay scoring để kiểm hai hạn chế: cosine bỏ biên độ; residual của các kênh có phân bố normal khác nhau. Đây là phép thử trên hai nhóm development đã dùng, không là xác nhận độc lập.

## Cơ sở và điều chưa được chứng minh

[EfficientAD](https://arxiv.org/abs/2303.14535v3) dùng student–teacher và giới hạn khả năng student bắt chước ngoài normal; bản WACV cũng hiệu chuẩn hai map bằng quantile validation. [PaDiM](https://arxiv.org/abs/2011.08785v1) mô hình normal bằng Gaussian của patch embedding. [Dinomaly](https://arxiv.org/abs/2405.14325v5) nhấn mạnh reconstruction lỏng và noisy bottleneck. Các nguyên lý này gợi ý tách scorer/distribution khỏi capacity. R37 dùng residual của decoder đã có, pooled diagonal variance và normal P95; không triển khai PaDiM per-location/full covariance hay EfficientAD teacher/student/autoencoder. Không suy ra điểm AD2 từ metric/dataset trong bài.

R34 cho thấy group feature đã giải thích phần lớn gain metal nhưng hồi quy wall shift. R36 chứng minh component tốt hơn chưa đủ khi fusion chỉ boost tại B≥1. R37 không tự mở rộng support hoặc sửa F7; trước tiên kiểm residual có tín hiệu tốt hơn trên cả hai nhóm không.

## Protocol đã khóa

[Cấu hình](../configs/experiments/modal/round11-residual-scoring-v1.json), cap4 USD, account3. Chỉ48 fit-original cũ để fit scalar dương mỗi group `alpha=sum(f*p)/sum(p²)`. Không fit alpha theo ảnh test. L2 thô không phù hợp vì loss cosine không ràng buộc biên độ prediction; L2 giữa unit vectors chỉ là2×cosine distance.

Control: cosine R33 không đổi. Mechanism control: `mean(r²)` với `r=f-alpha*p`. Primary: `mean((r-mu)²/(0.9*var+0.1*mean(var)))`, residual mean/variance fit pooled normal, F64 moments và F32 scoring. Cùng mean hai group, native resize/crop/sigma4/quarter; mỗi arm có P95 từ validation normal riêng. Không quét shrinkage hoặc chọn model theo category.

Normal gates: alpha/variance finite/positive; selected8 và audit8 mean score không quá3×fit mean ở cả hai candidate; cosine P95 relative error≤1e−6 và mọi normal cosine map RMS≤1e−5 so R33; peak≤60GiB. Các ảnh này đã được dùng trong nghiên cứu cũ, nên gate không là holdout toàn pipeline mới. Chỉ khi hai nhóm qua gate mới mở public RGB.

Public được tạo một shared forward pass để giảm teacher cost, không gradient/optimizer. Trước khi chấm GT candidate, cả hai control cosine all/regular/shift phải replay R33≤1e−10. Primary so cosine cần macro+0,01, worst≥−0,01, regular/shift macro không giảm; đồng thời so PCA anchor macro+0,015/worst≥−0,02; so R35 mean macro≥0/worst≥−0,02; so aligned-L2 macro+0,003/worst≥−0,01. Mọi gate giữ regular/shift không giảm. Aligned-L2 là đối chứng cơ chế, không tự thay primary sau khi đọc kết quả.

Preflight CPU120s; fit+normal GPU600s/category; public GPU600s/category; replay CPU400s/category; candidate score CPU900s/category; controller18000s. Không retry/tái dùng slot; tối đa hai worker mỗi stage. SDK gross mới+cap+reserve2≤25. Không bật early-stop/cache mới trong numerical path, giữ supplier R33 để replay; không mask/F1/fusion/private/production.

[Literature audit](studies/modal/round11-literature-audit.json) phân biệt nội dung nguồn và suy luận của dự án. Đăng ký thêm [R38 có điều kiện](../configs/experiments/modal/round11-conditional-fusion-v1.json) trước khi đọc quality R37: chỉ primary residual_z qua đủ bốn gate, app đóng và source/receipt đúng mới mở CPU actual-F7 riêng, cap0,25 USD. Nếu R37 không qua, không tạo reservation/launch R38 và không thay primary bằng aligned-L2 sau kết quả. Trước R38 vẫn phải replay F7 cũ đúng thứ tự R20≤1e−10.

## Kết quả hoàn tất

R37 **FAIL cả bốn quality gate**, sau khi numerical/normal/replay đều qua. Đã chấm264 ảnh; không có runtime failure. R38 không launch, không tạo reservation. [Hướng image-wise location](41-robust-image-location.md) được đăng ký trong khi R37 đang chạy public, trước khi đọc quality, rồi mới kích hoạt sau khi đóng R37.

| AU-PRO@0,05 | Cosine giữ nguyên | Aligned L2 | Residual distribution | PCA mean đối chứng |
|---|---:|---:|---:|---:|
| sheet_metal | **0,783667** | 0,625854 | 0,623184 | 0,701246 |
| wallplugs | 0,654032 | 0,587437 | 0,472627 | **0,707135** |
| Macro all | **0,718850** | 0,606645 | 0,547905 | 0,704190 |
| Macro regular | 0,731365 | 0,632781 | 0,554216 | **0,743442** |
| Macro shift | **0,717545** | 0,604895 | 0,547056 | 0,703580 |

Aligned L2 so cosine macro−0,112204; residual distribution−0,170944. Thêm mô hình normal residual so aligned L2 giảm macro0,058740, trong đó wall−0,114810. Không tăng shrinkage hoặc đổi alpha/weight sau kết quả để chọn lại trên cùng public.

![Scoring và normal pixel diagnostic](figures/round11-residual-scoring.png)

## Phân tích hạn chế có bằng chứng

**Không phải chỉ do shift ánh sáng.** Regular cũng giảm: metal cosine0,786934→distribution0,624973; wall0,675797→0,483459. Vì vậy chưa thể giải thích toàn bộ failure bằng ánh sáng test. Cũng không phải drift teacher/weights: cả52 validation cosine maps/P95,12 normal replay maps của worker public và6 AU-PRO control đều sai lệch0. GPU so NumPy khoảng10⁻⁷; alpha positive, variance không có entry âm trước clamp.

**Normal ổn định không đồng nghĩa giữ được lỗi.** Selected/audit-to-fit mean score ratio nằm khoảng0,973–1,005, tốt hơn nhiều gate3. Nhưng wall normal-shift pixel FPR giảm8,00%→6,05% trong khi recall GT regular/bad tại score≥1 giảm74,34%→63,12%. Metal recall cùng slice61,98%→54,36%. Đây là diagnostic tại score chuẩn hóa cố định, không phải recall tại cùng FPR, deployed masks hoặc server F1. Hạ báo sai normal chưa đủ nếu đồng thời làm yếu anomaly ranking.

**Scoring L2 đưa thêm nuisance norm vào mô hình đã học bằng cosine.** Với alpha dương, từng token có đẳng thức:

`||f-alpha*p||² = (||f||-alpha*||p||)² + 2*alpha*||f||*||p||*(1-cos(f,p))`.

Alpha global theo fit-normal loại một độ lệch scale cố định, không bảo đảm căn chỉnh norm theo từng ảnh/token. Vì vậy aligned L2 còn chứa norm mismatch và thay trọng số angular error. Đây là một cơ chế có thể giải thích sự kém tương thích, **chưa có phép đo thành phần để chứng minh term nào chi phối**. Kết quả không bác bỏ L2 khi student được huấn luyện đúng mục tiêu L2, PaDiM hay EfficientAD gốc.

**Covariance đường chéo chưa mô hình hóa nuisance tương quan.** Variance giữa các kênh khác nhau rất lớn; shrinkage cố định giúp tránh chia cho variance quá nhỏ, nhưng không bảo đảm các kênh bị downweight chỉ chứa nuisance. R37 thay cả mean/variance của residual như một rule hoàn chỉnh; không cô lập riêng centering so whitening. Không kết luận tăng width hoặc dùng full covariance sẽ tự khắc phục được failure này.

## Chi phí và kiểm chứng

Cap4 USD; reservation3,796364 USD; worker active estimate**1,361326 USD**, không gồm controller/build/startup/storage/egress, không phải hóa đơn. Đủ9 attempt receipt,0 runtime failure,0 started reservation thiếu receipt. App stopped,0 visible active MVI task ở closeout; account3 gross16,70136921 USD, giữ reserve2 dưới main cap25.

Peak normal15,217/15,516GiB. Alpha theo hai group metal1,764344/2,082904; wall2,011556/2,232861. [Validation/summary](studies/modal/round11-summary.json) kiểm29 source SHA, đúng48 fit/8 selection/8 audit, cùng weights/backend, control/P95/map replay, quyết định tái tính và production diff rỗng. [Kết quả gốc](studies/modal/round11-residual-scoring/result.json), [closeout](studies/modal/round11-residual-scoring/closeout.json).

## Bước phát triển ưu tiên theo kết quả

Không tiếp tục quét residual L2/variance trên hai nhóm này. Phép image-wise robust location đã đăng ký kiểm tra nuisance common-mode bằng một cơ chế khác; vẫn phải vượt cosine cũ và PCA mean để tránh chỉ thắng control distribution vừa suy yếu.

Nếu cơ chế đó chưa qua gate, ưu tiên **training objective và cách phân bổ gradient** thay scoring hậu nghiệm: một đối chứng pointwise cùng initialization/feature/draw/steps, candidate dùng hard-mining cosine giảm gradient ở token normal đã dễ reconstruct. Dinomaly gợi ý nguyên lý này; R33 compact chưa dùng hard-mining. Trước train, đo đầy đủ cache normal56 originals, RSS/transfer và parity loss/gradient/update; probe một ảnh trước đó chưa đủ. Không đồng thời tăng width hay thêm attention trong cùng ablation.

Hai nhánh còn thiếu được tách thành kế hoạch riêng: image-level classifier từ normal/synthetic full-frame có self-exclusion theo original để giảm quyết định `mask.any()` báo sai; và native ROI re-encoding với cặp crop-budget1×/2× để kiểm lỗi nhỏ. Chưa đăng ký cap/chưa chạy hai nhánh này. Các policy tốt hơn cần xác nhận trên category không tham gia chọn phương án và so đúng v6/LR2 khi cache khả dụng, trước bất kỳ private/rank claim nào.

Classifier phải xử lý đúng ràng buộc server: ClassF1 được suy từ mask không rỗng, nên classifier riêng cần quyết định giữ/empty mask và được chấm cùng SegF1/recall. Gate ngưỡng đơn giản trước đây đã làm ClassF1 giảm0,777→0,344 ([báo cáo tổng](00-final-report.md)); không lặp lại gate đó rồi gọi là classifier mới. Một head full-frame thật cần normal illumination hard-negatives, synthetic positives, self-exclusion khi dùng supplier memory và calibration ngoài fit. ROI cũng phải so crop1× với crop2× cùng coordinates/overlap/token-fit budget và hiệu chuẩn đúng context; đổi toàn ảnh sang crop đơn thuần từng gây drift ở các pilot cũ.
