# Hướng kiến trúc sau kiểm chứng vòng 3

Cập nhật ngày 05/12/2026, Asia/Saigon; đợt thử nghiệm bắt đầu ngày03/12. Kết quả vòng3 nằm trong [báo cáo vòng 3](../reports/32-round3-multibranch.md); CLS/mặt nạ trong [vòng4](../reports/33-cls-and-component-evidence.md). [R27/R28](../reports/34-local-subspace-pilot.md) kiểm local PCA và gói map/mask; [R29](../reports/35-directional-residual.md) kiểm illumination correction trên residual PCA. [R30/R31](../reports/36-fixed-reference-nn.md) đã dừng unit-NN/projection; [R32/R33](../reports/37-context-reconstruction.md) đã huấn luyện decoder foundation native và chấm đủ264 ảnh development. [R40–R42](../reports/42-routing-gradient-factorial.md) đã thực thi full-cache và factorial routing/mining; kết quả mới nhất ở mục10.

## Bằng chứng quyết định hướng đi

| Hướng đã kiểm tra trên sheet_metal và wallplugs | Đối chứng AU-PRO | Ứng viên AU-PRO | Quyết định |
|---|---:|---:|---|
| Truy hồi vị trí và top8 ảnh normal, cùng pool65.536 vector | 0,517495 | 0,360273 | Dừng giới hạn tham chiếu cứng |
| Adapter rank64 học cặp gain, cùng cosine bank48 ảnh | 0,411893 | 0,398853 | Dừng adapter này |
| MLP tái tạo normal, dropout0 so với0,2 | 0,334696 | 0,365550 | Dropout có ích trong ablation, nhưng chưa vượt CNN0,513177; không ghép |
| CNN+DINO bổ sung PCA native7B cố định, vòng R11 | 0,620696 | 0,703446 | Đã mở rộng kiểm chứng đủ8 nhóm bằng R20 |

Các đối chứng trong bảng có cấu hình khác nhau. Dòng adapter tách riêng tác dụng của adapter; chênh lệch với CNN64 ảnh còn chịu ảnh hưởng của số ảnh trong bank và cách chuẩn hóa. Chưa thể quy toàn bộ chênh lệch đó cho cosine.

R17 làm giảm điểm cả regular và shift. Metadata đủ coverage và fallback qua gate vẫn không bảo đảm ảnh tham chiếu được chọn phù hợp về ngữ nghĩa. Vì vậy không tiếp tục quét bán kính, topK hoặc chọn trọng số bằng chính các điểm public này. R18 cho thấy loss bất biến ánh sáng giảm không đồng nghĩa giữ được tín hiệu lỗi.

## 1. Giữ thí nghiệm 7B có đối chứng đầy đủ

R20 giữ nguyên công thức `B + 0.1*clip(PCA7B-1,0,3)*(B>=1)` trên toàn bộ1.084 ảnh public và8 category. AU-PRO macro tăng **0,570173→0,639820**, tăng cả8 nhóm và cả regular/shift; gate AU-PRO đạt. Cùng chính sách mặt nạ cố định, SegF1 macro giảm **0,520359→0,470773**, ClassF1 **0,797775→0,794180** và FPR ảnh normal tăng **0,975→1,0**. Cấu hình chưa đủ điều kiện thay production.

Báo cáo tách hai nhóm phát triển R11 khỏi sáu nhóm mở rộng. Không đổi công thức hoặc loại nhóm yếu sau khi xem điểm rồi gọi kết quả đó là xác nhận. R24 kiểm tra thêm đúng một phép `max(B,PCA7B)` không có trọng số từ cache đã khóa; đó vẫn là phát triển trên public dùng lại.

R24 đã hoàn tất: AU-PRO **0,608032**, SegF1 **0,205746**, thấp hơn tổ hợp có giới hạn. Giữ công thức R20 làm ứng viên scorer; không chọn max ba nguồn. Điều này không khắc phục được vấn đề mặt nạ của R20.

Bước tiếp theo cần ưu tiên mặt nạ và domain shift, xác nhận độ ổn định với draw ảnh normal/seed đã đăng ký, và đối chiếu pipeline v6/LR2 thực khi tìm lại được cache hoặc tái tạo đúng. Mốc private/top100 cần phép chấm phù hợp; public đã dùng nhiều lần không xác nhận thứ hạng đó.

Normal-image FPR cao cả ở B cho thấy đây là điểm yếu sẵn có, không chỉ phát sinh từ7B. Cần tách kiểm chứng scorer, hiệu chuẩn pixel và quyết định ảnh. Một lượt mới có thể kiểm tra global photometric context và calibration bằng ảnh normal giữ riêng dưới biến thiên sáng; mọi gain/window của cùng ảnh vẫn thuộc cùng fold. Các lỗi đổi tương phản cục bộ phải được giữ làm kiểm tra riêng để tránh lặp lại giả định gain-invariance của R18.

Với mask head, cần kiểm tra full-frame false positive trước public, đối chiếu lại các kết quả morphology R1 đã âm tính và không tiếp tục quét radius/threshold theo các điểm vừa thấy. Việc tăng AU-PRO không đủ để chấp nhận giảm SegF1 hoặc luôn reject ảnh normal.

## 2. Thử ngữ cảnh bằng CLS trên cùng backbone mạnh

[Dinomaly2](https://arxiv.org/html/2510.17611v3) dùng CLS làm mốc ngữ cảnh cho target tái tạo, cùng bottleneck có nhiễu, linear attention và ràng buộc tái tạo theo nhóm. Đây là cơ sở kỹ thuật cho giả thuyết riêng: trừ CLS khỏi patch trước khi fit PCA. **R25 đã kiểm tra và thất bại:** trên3 nhóm, cùng H100 cho fit/calibration/query, AU-PRO tổ hợp **0,551495→0,498720**, SegF1 **0,200971→0,116015**. Cả3 nhóm và regular/shift cùng giảm. Dừng phép trừ hệ số1; không chọn lại hệ số theo public. Phép thử không đánh giá decoder/objective đầy đủ của Dinomaly2.

Giả thuyết nối các kết quả hiện tại: một adapter chỉ nhìn patch có thể khó phân biệt thay đổi sáng toàn cảnh với thay đổi tương phản cục bộ do lỗi. R18 giảm loss gain-pair nhưng giảm AU-PRO; điều này gợi ý cần kiểm tra điều kiện hóa bằng ngữ cảnh toàn ảnh, thay vì tiếp tục ép bất biến mọi patch. Đây là suy luận để thiết kế phép thử, chưa phải nguyên nhân đã được cô lập của thất bại R18.

Thiết kế đã đăng ký và thực thi trong R25:

1. So sánh PCA patch nguyên bản với PCA trên `patch - CLS`, cùng7B, hai block38/39,64 normal, native grid và explained variance99%.
2. Lấy prefix và spatial tokens từ cùng một lượt encoder. Mã EVA trong timm1.0.30 có `forward_intermediates(..., return_prefix_tokens=True)`; prefix đầu tiên là CLS khi model có class token. Kiểm tra số prefix/register token và shape thực trên GPU trước khi fit.
3. Giữ `(grid_h, grid_w)` thật; không suy ra căn bậc hai số token. Ảnh sheet_metal cần bảo toàn lưới66×264 và tọa độ native.
4. Fit lại cả hai nhánh trên cùng GPU/backend. Không ghép tham số PCA A100 với encoder H100 khi gate tương thích chưa đạt.
5. So sánh hai scorer và hai tổ hợp thay đúng nguồn7B: `B+bonus(PCA_raw)` với `B+bonus(PCA_CLS)`. Tránh cộng chồng hai tín hiệu PCA gần nhau để che tác dụng của thay đổi kiến trúc.
6. Khóa gate macro+0,015, worst category−0,02, regular/shift không giảm; chỉ đánh giá public sau normal gates. Không chọn CLS weight theo public.

## 3. Local subspace cần kiểm chứng trên foundation features

[LocalSubspaceAD](https://arxiv.org/html/2611.32424v1) chia feature normal thành các cụm rồi lấy residual nhỏ nhất tới PCA của từng cụm. Thí nghiệm của bài dùng foundation features và few-shot; kết quả đó không thay thế phép đo AD2 của dự án.

R8 đã bác bỏ cấu hình local PCA trên CNN đang thử. Một lượt mới trên7B chỉ hợp lý như giả thuyết thay biểu diễn: đối chứng global và local phải cùng7B/backend, cùng64 ảnh và cùng token sampling. Có thể đăng ký một K nhỏ cố định, ví dụ4, theo khả năng tính toán; không chọn K từ category public yếu.

R27 đã thực thi: fit centroid bằng subset normal cố định, phân toàn bộ token normal và cập nhật centered moments F64 theo cụm. Coverage của mỗi cụm đủ64 ảnh;16 PCA fit qua numerical gates. Map global phát lại sai số0 trên52 normal và264 public. Tuy nhiên AU-PRO macro **0,703441→0,691565**, SegF1 **0,299824→0,258060**; regular/shift cùng giảm và worst category−0,027585. Tổng gate FAIL; dừng cấu hình K4, không quét K theo public này.

Thiết kế đã khóa K4/seed0 và64 normal R25: lấy256 token/ảnh để fit centroid ở block38 rồi tích lũy moments theo nhóm qua lượt encoder thứ hai. Hai layer phải dùng cùng component khi query; mean residual theo layer trước min component. Chuẩn hóa P95 thay vì pooled-noise của bài; không gọi đây là tái lập LocalSubspaceAD. Giữ global PCA7B làm đối chứng tiếp theo.

## 4. Decoder tiếp theo phải kiểm tra giả thuyết mới

R19 chỉ là MLP pointwise trên CNN. Nó không kiểm tra decoder attention hay CLS của Dinomaly2, và không qua gate để mở rộng tự động. Một lượt mới cần lý do riêng: khả năng phân biệt của foundation features và tương tác giữa patch, thay vì kéo dài MLP hiện tại.

R33 đã kiểm bốn tầng7B9/17/25/33 và hai decoder cùng6,84 triệu tham số: contextual macro0,687970, pointwise0,718850, PCA anchor0,658340. Pointwise tăng metal0,633851→0,783667 nhưng wall giảm0,682830→0,654032; attention còn giảm cả hai nhóm so pointwise. Không chọn arm theo category hoặc mở fusion từ macro này. Phép tiếp theo cần PCA cùng feature/số ảnh để tách lợi ích của representation khỏi decoder, đồng thời profile cache normal/early-stop trước train dài.

Audit [mã tham chiếu đã pin](../reports/studies/modal/native-normal-models/source-audit.json) phát hiện các ràng buộc cần xử lý trước khi dùng: bản preview khác cấu hình bài, trainer chấm test định kỳ và resize mask256, model suy ra grid vuông từ căn bậc hai số token. Bản thích nghi AD2 phải truyền grid chữ nhật, chọn checkpoint bằng normal holdout và chấm native sau khi khóa checkpoint. Không sao chép lựa chọn epoch dựa vào test.

Nếu đăng ký decoder foundation, tách từng yếu tố: feature supplier, noisy bottleneck, spatial mixer và objective. Bắt đầu bằng normal-only shape/backward/VRAM và full-frame coverage; giữ fold theo ảnh gốc. Không coi một cải thiện loss normal là bằng chứng phát hiện lỗi.

ReConPatch đầy đủ cũng chưa được kiểm chứng: R18 dùng objective gain-pair riêng. Nếu quay lại hướng này, cần một protocol quan hệ pairwise/contextual có đối chứng phù hợp, thay vì mặc định mọi thay đổi gain phải bị loại khỏi feature.

## 5. Khóa backend và cache trước khi giảm chi phí

| GPU, cùng khung normal2448×2048 | Median forward | USD/1.000 lượt sau khởi động |
|---|---:|---:|
| A10 | 8,2239s | 4,1147 |
| A10040GB | 2,8865s | 2,2460 |
| A10080GB | 2,8453s | 2,5301 |
| H100 | 1,4713s | 1,9009 |

Đây là ba lần lặp trên một khung normal, gồm GPU+4CPU+64GiB trong giá theo giây; chưa gồm tải model, controller, build, storage và egress. Tải model biến động khoảng18–46s. Phép đo F64 PCA chỉ dùng một ảnh normal, không phải thời gian fit64 ảnh.

H100 giảm khoảng24,9% chi phí forward so với A10080 ở phép đo này. Tuy nhiên R23 có6/8 layer-map vượt RMS1% khi dùng lại PCA A100, dù Pearson đều trên0,999. Không kết luận hai backend sai khác về accuracy chỉ từ phép đo đó, và không dùng chúng như cache thay thế lẫn nhau.

Cache mới cần ghi GPU thực/compute capability, phiên bản torch/timm/CUDA, dtype, TF32/SDPA/determinism, chính sách RoPE và SHA trọng số. Một pipeline H100 mới phải fit và hiệu chuẩn nhất quán trên H100 rồi đánh giá có đối chứng. Thí nghiệm R20 đang giữ A10080 đã đăng ký.

## 6. Ghép có học cần loại self-match từ mọi supplier

Cache head cũ không đủ điều kiện ghép thẳng với CNN bank64: audit trước cho thấy16 ảnh head-train thuộc bank CNN. Score dùng học combiner cần được tạo theo fold, với query normal nằm ngoài bank hoặc tập fit của mọi supplier được đưa vào head. Chia ảnh gốc trước; mọi gain/window cùng ảnh giữ nguyên fold.

Ưu tiên full-frame normal calibration và coverage của mọi cửa sổ. Với19 normal validation, số patch lớn không biến thành số quan sát ảnh độc lập lớn; không tuyên bố FPR ảnh1% chỉ từ histogram pixel hoặc lượng patch. Một cấu hình mặt nạ có ít false positive vẫn cần kiểm tra giữ recall lỗi mảnh/ít tương phản.

R26 đã chạy bộ lọc component-mass normal-only trên đúng8 nhóm R20: SegF1 **0,470773→0,502846**, FPR normal **1,0→0,194949**, nhưng ClassF1 **0,794180→0,750168**. Tổng gate FAIL. Phần normal giữ riêng chỉ độc lập với cutoff mới; P95/ngưỡng pixel cũ từng dùng toàn bộ validation, nên không phải holdout toàn pipeline. Không quét cutoff theo các kết quả public này.

R28 đã dựng và đọc lại1.084 mask PNG: giữ map7B, dùng mask B cũ trên toàn bộ8 nhóm. AU-PRO kế thừa0,639820; SegF1 trở lại0,520359, ClassF1 0,797775, FPR normal0,975. Đây là xác minh gói ghép hai nguồn đã đo, không phải kiến trúc mới. Nhánh ảnh tương lai vẫn phải chuyển quyết định sang mask rỗng/mark cho server; một nhãn ảnh riêng không thay thế ClassF1 từ mask.

## 7. Ưu tiên phép thử tiếp theo theo cơ chế

| Cơ chế | Phép so sánh cần khóa | Điều kiện dừng trước mở rộng |
|---|---|---|
| Quyết định ảnh riêng | Giữ scorer; huấn luyện nhánh ảnh trên normal ngoài fit của mọi supplier và synthetic full-frame; giữ fold theo ảnh gốc | Không qua full-frame normal/recall chẩn đoán thì dừng; không dùng `mask.any()` làm bằng chứng classifier |
| Sửa hướng residual ánh sáng | R29 PCA có gain nhỏ nhưng FAIL gate; bước mới cần giữ reference NN gốc và so standalone trước ghép B | Cần qua proxy normal, vượt raw NN và không dưới PCA standalone; không chỉ chọn gain so với một đối chứng yếu |
| Re-encoding vùng lỗi nhỏ |4 ROI cố định, đối chứng cùng crop budget, giữ native geometry và chính sách chọn vùng đã khóa | Không qua coverage/finite/chi phí hoặc làm tăng false positive full-frame thì dừng |
| Normal nhiều mode trên7B | R27 K4 đã FAIL; chỉ quay lại nếu có giả thuyết cơ chế và đối chứng mới | Không đổi K/layer để chọn lại bằng các điểm public vừa thấy |

Nguồn mới: [TRAC-AD](https://www.mdpi.com/2079-9292/15/23/5488) gợi ý giữ retrieval gốc và hiệu chỉnh hướng residual; đây khác adapter feature R18. [HiFRA-AD](https://www.mdpi.com/2073-8994/18/11/1922) gợi ý re-encoding chọn vùng; điểm AD2 trong bài dùng @0,30 nên không dùng làm đích số cho @0,05. Chi tiết và các regression trong nguồn nằm ở [audit vòng4](../reports/studies/modal/round4-literature-audit.json). Cả hai chưa được triển khai/cấp reservation trong vòng4; các bảng trên là thiết kế của dự án, không tuyên bố tái lập bài.

R29 tiếp nối riêng nguyên lý fixed-reference trên PCA7B, không phải NN của TRAC-AD: AU-PRO **0,703441→0,704367**, scalar control0,703192; gain raw+0,000926, gain scalar+0,001175, regular−0,000140. Normal proxy qua nhưng cả primary và directionality gate FAIL. Giữ PCA/global và mask B; không quét rank/strength theo public. Thiết kế NN ở trên là giả thuyết chưa chạy, chưa cấp cap; cần token/reference mới vì cache score không chứa vector để khôi phục residual.

Các thay đổi tiếp theo cần đăng ký trước khi chạy, cùng trần chi phí và điều kiện dừng. Không tự nộp private hoặc thay production từ các phép thử này.

## 8. Cập nhật đối chứng R34/R35

[R34/R35](../reports/38-matched-layer-controls.md) đã cô lập smoothing, calibration, số ảnh và feature. Group-PCA48 đạt metal0,803214/wall0,649801, nên gain metal không cần decoder nhưng không qua worst-category. Wall group regular0,810589, shift0,646156 gợi ý điểm yếu robustness của representation. Pointwise/contextual tại score≥1 có recall wall regular/bad giảm trong khi background pixel FPR gần như bằng PCA; cần bảo toàn tín hiệu lỗi nhỏ thay vì chỉ giảm FP.

Phép mean50/50 được đăng ký trước khi đọc quality R34, normal calibrated, cải thiện cả hai nhóm so anchor: metal0,633851→0,701246, wall0,682830→0,707135; macro+0,045850, cả primary/anchor gates PASS. Đây là component screen trên hai nhóm development cũ, chưa là F7/v6 hay top100 gain. [R36](../reports/39-balanced-fusion.md) kiểm một supplier replacement trong F7 hiện tại, không quét weight.

Normal probe xác nhận early-stop33 và cache F32 giữ loss/gradient/one-update parity0; teacher giảm13–14%, cache-hit step nhanh12–14,5 lần trên một original/category (chưa gồm fill/full training). Spectrum cho thấy output rank256 có thể hạn chế biểu diễn, nhưng MSE tail không suy ra cosine/AU-PRO; ablation capacity/scoring cần matched feature và role trước khi mở rộng.

R36 đã hoàn tất: F7 macro0,703441→0,708198, delta+0,004757 dưới gate0,01, nên FAIL; metal+0,014980, wall−0,005466. All/regular/shift của F7 cũ replay lỗi0. Wall standalone mean tăng nhưng F7 giảm, cho thấy tác dụng phụ thuộc policy ghép. Chỉ11,86%/21,37% quarter pixels đủ điều kiện B≥1; không tăng boost theo public. Ưu tiên scoring ablation giữ nguyên weights trước khi tăng decoder capacity, rồi kiểm fusion calibration/support bằng một policy khóa từ normal/synthetic. Chẩn đoán GT-native sau R36 được ghi riêng trong report39, không đổi quyết định gate.

## 9. Cập nhật R37 và hướng kiểm chứng tiếp

[R37](../reports/40-residual-distribution-scoring.md) đã bác bỏ hai scoring cụ thể trên decoder cosine đã đóng băng: aligned L2 macro0,606645 và residual-distribution0,547905, dưới cosine0,718850. Numerical/normal/control replay đều qua,6 AU-PRO control lỗi0; selected/audit normal ổn định nhưng recall lỗi và cả regular AU-PRO đều giảm. Không diễn giải normal variance ổn định hoặc FPR thấp hơn là giữ anomaly tốt hơn. Không mở conditional F7 R38 và không quét shrinkage để chọn lại trên cùng public.

[R39](../reports/41-robust-image-location.md) kiểm một cơ chế khác: ước lượng image-wise bias bằng lower median của64 spatial-block residual means, giữ alpha/variance cũ. Fixture chỉ bảo đảm feature-offset invariance và cũng chỉ rõ nguy cơ xóa global fault; không suy ra RGB illumination invariance. Lỗi kernel CUDA median ở lần đầu được giữ receipt riêng; stable-sort recovery giữ cùng statistic, source/gates và deterministic mode.

Ưu tiên sau các phép score-only: huấn luyện đối chứng/candidate cùng pointwise architecture, cùng initialization và500 steps, chỉ đổi gradient allocation của cosine theo normal hard-mining. [Dinomaly §3.4](https://arxiv.org/html/2405.14325v5#S3.SS4) mô tả giảm gradient các token dễ còn0,1 thay vì stop hoàn toàn; đây là cơ sở thiết kế, không phải bằng chứng AD2. Candidate cần khóa fraction/schedule trước training, chọn checkpoint chỉ bằng normal selection, rồi audit và public gates như R33. Không đồng thời thay width/attention hoặc chọn theo category.

Trước khi cấp cap training, phải đo cache56 originals thực tế: identity RGB/weights/backend, F32 readback, loss/gradient/one-update parity, host RSS≤56GiB và peak VRAM≤60GiB. Dùng số đo để tính timeout/cap mới từ SDK; estimate29,8/33,5GiB cache và probe một ảnh trước đây chưa chứng minh full cache vận hành được. Cache trong RAM ưu tiên trước khi ghi hàng chục GiB vào volume. Chưa launch hoặc cấp reservation cho hard-mining training này.

[Tính lại từ token count R37 thực đo](../reports/studies/modal/round11-cache-feasibility.json) cho đúng29,777/33,469GiB target56; cộng fit48 vào host peak R33 đang giữ selection8 dự phóng36,461/40,231GiB RSS, **chưa phải phép đo full-cache mới**. Không build toàn bộ cache unpinned rồi sao chép cả cache sang pinned memory vì có thể vượt64GiB; nếu cần pinned transfer thì cấp đích theo từng original, đo cả staging peak. Cache target từ `no_grad`, không đưa inference tensor không hợp lệ vào decoder backward. Giữ8 audit originals ngoài prefill đến sau khóa checkpoint; reset RNG sau prefill để cặp head giữ initialization/draw/dropout giống nhau.

Kernel candidate có thể giữ forward loss chính xác như control bằng `p_detached+(p-p_detached)*w`, với weights token lấy từ cosine error đã detach; gradient token dễ được giảm, gradient token khó giữ nguyên. Cần kiểm finite/gradient/tie handling bằng GPU stable sort trước train, chọn fraction/schedule một lần trước public. Đây là thiết kế của dự án, chưa thực thi hoặc chứng minh cải thiện; không dùng loss thấp hơn làm bằng chứng anomaly tốt hơn.

Nhánh ClassF1/SegF1 cần image classifier full-frame thật và chấm mask gating cùng recall; gate ngưỡng đơn giản từng fail mạnh. Nhánh lỗi nhỏ cần paired ROI crop1×/2× cùng context/budget. Hai nhánh cần protocol/self-exclusion/normal calibration riêng, không dùng GT public để chọn ROI, mask hoặc threshold. Chưa có private upload hay xác nhận top100 mới từ R37/R39.

R39 stable-sort đã hoàn tất: macro0,547905→0,553148, không qua mức+0,01, vẫn dưới cosine0,718850/PCA mean0,704190. Mọi control replay error0; toàn bộ app đã đóng. [Thiết kế factorial trong report41](../reports/41-robust-image-location.md) bổ sung một operator input có cùng6,84M tham số: giữ group riêng ở projection128+128 thay average trước bottleneck, kết hợp/đối chứng hard-mining bằng factorial2×2. Đây là bước kiến trúc tiếp theo có thể kiểm cùng cache và cosine inference, chưa có training/reservation. Không tiếp tục chọn lại score-only rule từ các kết quả đã fail.

## 10. Kết quả full-cache và factorial R40–R42

Mục9 ghi trạng thái thiết kế trước khi chạy; [report42](../reports/42-routing-gradient-factorial.md) là kết quả thực thi mới. Full cache56 originals F32 unpinned đạt host RSS35,77/39,46GiB và VRAM<18GiB, bit/stride/loss/gradient/one-update parity0. Bốn head cùng6.838.784 tham số/category đã train đủ500 bước, qua normal/audit, tái tạo control R33 với selected-state max-abs0 và cả năm selection-loss error0. Teacher64 thay516 lượt, main fit228,997/279,574s; chưa gọi tỷ số thời gian hai study khác head là matched-workload speedup.

AU-PRO macro control0,718850; routing riêng0,719978; mining riêng0,756727; tổ hợp primary0,757110. Mining cải thiện metal/wall+0,027204/+0,048551, regular/shift cùng tăng. Tổ hợp qua bốn gate nhưng fail lợi ích bổ sung so mining riêng: +0,000383<0,003. R43 actual-F7 không đủ điều kiện, không launch/reserve hoặc thay primary. Các control replay map/P95/metric sai lệch0; mọi app stopped/0 task, không worker lỗi. Chi phí worker active tổng2,516901 USD, chưa gồm controller/startup/storage/egress; account3 gross snapshot21,22156836, giữ reserve2/main cap25.

Hướng ưu tiên mới là **xác nhận mining riêng**, giữ fraction80% easy-gradient0,1 và cùng500 steps, trước khi thêm kiến trúc. Cần study mới khóa seed1/2, đối chứng ghép cặp và thứ tự category mở rộng; không gọi các category đã dùng trước đây là held-out của toàn dự án. Chưa cấp cap/reservation cho follow-up. Actual-F7 với mining riêng cần protocol mới sau xác nhận, không tái sử dụng conditional R43 đã fail activation.

Normal-shift pixel FPR wall8,00%→11,17% dù AU-PRO tăng; diagnostic recall anomalous-regular74,34%→83,03%. Điều này giữ calibration/mask/nhánh ảnh là vấn đề riêng, chưa được sửa bằng ranking gain. Nếu wall còn yếu sau xác nhận, cô lập feature hai target late38/39 so group9/17+25/33 với cùng mean/standard decoder trước khi kết hợp mining; chưa đồng thời tăng width hoặc attention. Không có mask/private/top100 gain mới; rice M02 vẫn FAIL và cache v6/LR2 chưa khôi phục.

## 11. Mining-only qua seed mới, F7 replacement thất bại

[R44–R47](../reports/43-hard-mining-seed-replication.md) đã hoàn tất. Account4 chuẩn bị pinned7B/public data và replay đầy đủ seed0 std/mining: raw normal arrays/P95 và12 public metrics sai lệch0. Bốn head mới/category, cùng6,84M tham số/500 steps, qua mọi cache/normal/audit gate. Seed1 macro0,714464→0,751315, seed2 0,720482→0,755331; pool chỉ hai seed mới0,717473→0,753323, metal+0,023682/wall+0,048019, regular+0,046591/shift+0,033964. Cả5 safeguards PASS. Đây là training-seed stability trên cùng64 normal/two-category development, chưa là category/private confirmation.

R47 dùng checkpoint mining seed0 đã chọn trước kết quả seed mới, giữ F7 boost0,1/clip3/B≥1. Control replay6 metrics sai lệch0 nhưng actual-F7 macro0,703441→0,679772, wall−0,045440, regular/shift cùng giảm: FAIL. Bonus active giảm metal5,23%→3,42%, wall7,51%→5,36%; chưa chứng minh calibration hay mất tín hiệu bổ sung với B là nguyên nhân chính. Không tăng weight hoặc chọn seed khác sau public. Mọi app đã stopped/0 task; tổng worker estimate2,159037 USD, không gồm controller/build/storage/egress.

Ưu tiên mới là phép2×2 CPU giữ nguyên weights/B-support: supplier PCA/mining × mapping hiện tại `s/q95−1` hoặc tail-normal `(s−q95)/(q99−q95)`. Cùng validation normals/native quantiles, q99>q95/finite guard, replay hai F7 controls và có PCA-tail control; phải khóa primary/gates/cap riêng trước execution. Đây là giả thuyết chưa chạy, không tự coi scale là nguyên nhân đã được sửa. Sau đó mở rộng mining qua sáu category còn lại theo thứ tự khóa, profile geometry/full-cache trước cấp cap. Các nhóm đó đã dùng ở nghiên cứu AD2 trước, không gọi held-out toàn dự án.

Normal-shift pixel FPR wall trung bình hai seed mới8,05%→11,10% dù recall tăng. Giữ mask/image calibration là nhánh riêng có self-exclusion/recall safeguards; chưa có SegF1/ClassF1/private/top100 gain mới và production vẫn đóng băng.

## 12. Protocol tiếp theo đã cụ thể hóa

[Kế hoạch R48 và mở rộng category](23-calibration-and-category-expansion.md) khóa phép supplier×mapping2×2 trên CPU, primary mining-tail và ba đối chiếu bắt buộc, q95/q99 native từ cùng normal originals, hai global replay barriers và cap account3 mới0,50 USD. Worker và unit tests đã được triển khai; trạng thái execution/kết quả sẽ ghi riêng, không diễn giải protocol như bằng chứng chất lượng. Mở rộng can→fabric→fruit_jelly→rice→vial→walnuts cần normal-only profile rồi mới cấp cap training. Không thay gate R47 hoặc chọn best seed/quantile từ public.

R48 đã hoàn tất ngày06/12: [report44](../reports/44-normal-tail-calibration.md). Mining-tail đạt macro0,754847 so PCA-current0,703441/mining-current0,679772/PCA-tail0,703428; cả ba contrast gates PASS, primary metal+0,076803/wall+0,026009 và macro regular/shift cùng tăng. Hai F7 controls replay12 metrics sai lệch0, mọi worker completed, app stopped/0 task, worker-active estimate0,047745 USD. Gain đến từ mapping đã khóa trong cùng supplier/weights/B-support; chưa là bằng chứng illumination invariance hoặc mask/private gain. Wall regular vẫn kém PCA-tail0,002665, nên không nói mọi category/subset đều thắng mọi arm.

Ưu tiên tiếp theo là normal-only profile sáu category theo thứ tự đã khóa, rồi đăng ký paired standard/mining và F7-tail comparison trên toàn bộ coverage. Không quét lại quantile/weight từ R48. Chưa cấp cap training/profile mới hoặc promote production; nhánh mask/image và cache LR2/v6 vẫn cần xử lý riêng.
