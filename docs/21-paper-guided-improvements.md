# Phối hợp biểu diễn đặc trưng và mô hình normal

Cập nhật **04/12/2026**, Asia/Saigon.

Ứng viên tốt nhất về **AU-PRO trong đợt này** là giữ CNN+DINO và bổ sung PCA native DINOv3 7B có giới hạn. Trên đủ **8 category, 1.084 ảnh public**, macro tăng **0,57017 → 0,63982**, tức **+6,96 điểm phần trăm**; cả8 nhóm, regular và shift đều tăng. Đối chứng CNN/B của hai nhóm R11 phát lại đúng. Đây là dữ liệu phát triển đã dùng lặp lại; chưa xác nhận top100 private hoặc tái lập v6/LR2.

**Mặt nạ còn yếu:** với chính sách P95×1,3 và morphology cũ, SegF1 macro giảm **0,52036 → 0,47077**, ClassF1 **0,79778 → 0,79418**. FPR ảnh normal trên public rất cao. Chưa thay production từ kết quả này.

Max cả ba nguồn từ cache đạt AU-PRO **0,60803**, SegF1 **0,20575**, thấp hơn công thức có giới hạn. Ba nhánh CNN mới cũng không qua gate: truy hồi ngữ cảnh **0,51749 → 0,36027**; adapter gain-pair **0,41189 → 0,39885**; decoder dropout tăng **0,33470 → 0,36555** nhưng vẫn dưới CNN **0,51318**. Không ghép các nhánh đó theo protocol hiện tại.

Phép đo normal trên cùng frame cho thấy H100 có chi phí forward sau khởi động thấp hơn A10080 khoảng25%. Khi dùng lại PCA A100,6/8 layer-map H100 vượt RMS1%; cần fit/hiệu chuẩn và kiểm chứng nhất quán theo backend. R20 giữ A10080; R25 đã fit lại cả raw và CLS trên đúng H100.

**Vòng4 đã hoàn tất:** PCA `patch−CLS` trên can/sheet_metal/wallplugs làm AU-PRO tổ hợp giảm **0,551495→0,498720**, giảm cả3 nhóm và regular/shift; dừng cấu hình này. Bộ lọc component-mass trên8 nhóm giữ scoremap R20, tăng SegF1 **0,470773→0,502846**, giảm FPR normal **1,0→0,194949**, nhưng giảm ClassF1 **0,794180→0,750168**; tổng gate FAIL. [Báo cáo R25/R26](../reports/33-cls-and-component-evidence.md) lưu paired bootstrap, giới hạn normal holdout và hai hướng từ TRAC-AD/HiFRA-AD. Chưa ghép các nhánh mới vào production.

**R27/R28 đã hoàn tất:** local PCA7B K4 làm AU-PRO pilot giảm **0,703441→0,691565**, SegF1 **0,299824→0,258060**; dừng cấu hình. Gói map7B + mask B trên8 nhóm đã kiểm SHA/ID và đọc lại đủ1.084 PNG: giữ AU-PRO **0,639820**, phục hồi SegF1 **0,520359**, ClassF1 **0,797775**. Đây là khắc phục regression bằng ghép các đầu ra đã đo; FPR normal vẫn **0,975**, chưa giải quyết được báo giả. [Báo cáo và artifact R27/R28](../reports/34-local-subspace-pilot.md) phân biệt phép thử kiến trúc với xác minh gói ghép.

**R29 đã hoàn tất:** hiệu chỉnh hướng ánh sáng trong residual PCA block39 qua normal gates (giảm24–30% phản ứng ánh sáng, giữ90–96% phản ứng contrast cục bộ). AU-PRO pilot **raw0,703441 / directional0,704367 / scalar0,703192**. Gain rất nhỏ và regular giảm nhẹ; cả primary/directionality gate FAIL. Không thay gói R28. [Báo cáo R29](../reports/35-directional-residual.md) giữ rõ giới hạn của proxy4% diện tích và đề xuất tiếp theo: reference nearest-neighbor cố định, khác residual affine PCA đã thử.

[Báo cáo vòng3 và biểu đồ](../reports/32-round3-multibranch.md) lưu đủ kết quả, gate, checksum và chi phí. [Thiết kế kiến trúc tiếp theo](22-round3-next-architecture.md) cập nhật sau R25–R29: ưu tiên residual với reference NN cố định và quyết định ảnh gắn với mask server, đồng thời giữ decoder foundation là giả thuyết riêng. Bài báo và mã tham chiếu đã được [audit nguồn](../reports/studies/modal/round3-literature-audit.json).

Các thử nghiệm PCA/OAS trên CNN và full whitening KNN đã thất bại. Không tiếp tục quét covariance theo những điểm public đó. [Báo cáo R11 hai category](../reports/31-native-7b-pca-compositions.md) lưu đăng ký ban đầu; các phần dưới giữ diễn tiến giả thuyết và đăng ký cũ. Trạng thái hiện tại nằm ở đầu tài liệu và báo cáo vòng3/vòng4.

## Bài báo và điểm yếu cần xử lý

| Nguồn gốc kỹ thuật | Cơ chế có thể sử dụng | Điểm yếu trong dự án và phép kiểm chứng |
|---|---|---|
| [LocalSubspaceAD](https://arxiv.org/html/2611.32424v1) | PCA riêng cho các nhóm patch normal; so residual với các nhóm | Kiểm tra liệu PCA toàn cục chấp nhận quá rộng các kiểu bề mặt. Pilot WRN native dùng tám nhóm cố định, không phải tái lập backbone của bài |
| [OAS](https://scikit-learn.org/stable/modules/generated/oas-function.html), [PaDiM](https://arxiv.org/abs/2011.08785) | Covariance có regularization, tính Mahalanobis trên đặc trưng CNN | Đối chứng bổ sung cho scorer residual. Covariance pooled của pilot khác covariance theo vị trí của PaDiM |
| [ReConPatch](https://arxiv.org/abs/2305.16713v3) | Học điều biến tuyến tính của feature bằng contrastive learning với quan hệ pairwise/contextual | Kiểm tra khoảng cách feature có đang nhạy với biến thiên không liên quan đến lỗi; cần đánh giá cả giữ nhạy với lỗi nhỏ lẫn ổn định với ánh sáng |
| [Dinomaly2](https://arxiv.org/html/2510.17611v3) | Bottleneck có nhiễu, tái tạo feature và điều kiện theo ngữ cảnh | Hướng normal-only để kiểm tra cách học khác với decoder phân loại synthetic hiện tại |
| [Cascade Patch Retrieval](https://arxiv.org/abs/2308.06748) | Chọn ảnh normal tham chiếu trước khi tìm patch tại vùng tương ứng | Kiểm tra lỗi bị khớp với patch normal ở bề mặt/vị trí không liên quan |

Các số điểm MVTec AD, VisA hoặc image AUROC trong bài không thay thế AU-PRO@0,05 của AD2. Chỉ số của pipeline dự án phải tính lại trên native pixels và cùng ID/capture.

## Vòng đang kiểm chứng mô hình normal

Mỗi category dùng 64 ảnh normal đã khóa, mỗi ảnh 1.024 vector CNN 512 chiều trước coreset. Đối chứng KNN dùng bank cũ. PCA toàn cục, PCA cục bộ và OAS dùng cùng pool vector, nhờ vậy sự khác biệt giữa ba scorer không đến từ thay backbone hoặc lấy thêm ảnh normal.

Fit đã qua kiểm tra trực chuẩn, probe trực giao, năng lượng residual và whitening. Hai category đều có đủ mẫu ở tám cụm. Số chiều giữ lại không mặc định thấp hơn khi chia cụm: sheet_metal có PCA toàn cục rank 346, local rank 287–347; wallplugs có global rank 318, local rank 264–328. Hiệu quả phải được quyết định bằng query, không suy ra từ rank.

OAS cho condition number khoảng **101.218** và **311.386**, dù phép whitening float64 đạt kiểm tra. Các patch trong cùng ảnh tương quan nên 65.536 vector không tương đương 65.536 quan sát độc lập. Vì vậy cần kiểm chứng sai số CPU/GPU trước khi đọc public; covariance ổn định về số học chưa bảo đảm phân biệt lỗi tốt.

Lượt query đăng ký PCA cục bộ làm primary; PCA toàn cục và OAS là secondary, không chọn scorer cao nhất rồi gọi là xác nhận. Cả hai category phải qua gate số học và hình học trên full-frame validation normal trước khi mở public. Gate này không phải chứng nhận FPR trên normal.

Kết quả query đã có: macro CNN KNN **0,51318**, PCA toàn cục **0,11333**, PCA cục bộ **0,10445**, OAS tới mean **0,06406**. Primary thất bại ở cả hai category và cả regular/shift; phép ghép điều kiện bên dưới đã được bỏ qua theo protocol. [Báo cáo kiểm chứng](../reports/28-native-normal-scorer-pilot.md) có replay, gate và chi phí. Kết quả này loại adaptation trên feature WRN đang thử, không bác bỏ cấu hình foundation model của các bài báo.

Phép ghép chỉ chạy nếu PCA cục bộ vượt gate đứng riêng: macro AU-PRO hơn CNN ít nhất 0,015, không category nào giảm quá 0,02 và macro regular/shift không giảm. Khi đó dùng đúng một công thức đã khóa:

```text
B = frozen max(CNN/P95, DINO/P95)
F = B + 0.1 * min(max(local/P95 - 1, 0), 3) * (B >= 1)
```

Công thức giữ cả hai nguồn cũ và giới hạn phần cộng thêm tối đa 0,3 đơn vị điểm. Nó vẫn có thể giảm AU-PRO vì đổi thứ tự điểm; kết quả phải so với chính B, không so với KNN yếu hơn. Nếu primary thất bại, dừng phép ghép này theo protocol.

## Kết hợp covariance với KNN thay vì khoảng cách tới mean

Phép thử kế tiếp đã đăng ký giữ bank R3 và đổi cả bank lẫn query sang tọa độ whitened bằng OAS đã fit. Điểm mới là khoảng cách tới **láng giềng normal gần nhất**, không phải khoảng cách tới mean của toàn bộ normal. Giả thuyết riêng của dự án là phép biến đổi covariance có thể điều chỉnh độ quan trọng từng hướng feature trong khi bank vẫn giữ các kiểu normal rời nhau.

Không đổi coreset, không fit lại covariance, không thêm ảnh hoặc quét mức whitening. Trước khi đọc public, kiểm khoảng cách GPU với Mahalanobis tính bằng cách giải covariance float64 trực tiếp trên normal. So sánh với KNN Euclidean cũ, sau đó chỉ chạy công thức ghép giới hạn nếu standalone gate đạt. Đây là thử nghiệm mới sau kết quả PCA/OAS âm tính, không phải xác nhận độc lập hay tái lập ReConPatch.

Vòng này cũng đã hoàn tất: macro whitened KNN **0,07922**, giảm ở cả hai category và cả regular/shift. Phép ghép điều kiện không chạy. [Báo cáo metric KNN](../reports/29-native-whitened-knn.md) xác nhận khoảng cách khớp nghiệm Mahalanobis trực tiếp và đối chứng replay đúng. Dừng quét covariance/whitening theo các điểm public này; ưu tiên thay feature hoặc điều kiện theo ngữ cảnh.

Với hướng truy hồi không gian, `candidate_indices` của bank R3 còn cho phép khôi phục ảnh nguồn bằng `index // 1024` và vị trí lattice bằng `index % 1024` trong lưới 16×64 đã khóa. Bước fit vừa kiểm bank bằng đúng các hàng candidate đó. Một thử nghiệm có thể giữ nguyên bank và thêm điều kiện vị trí, với fallback global khi thiếu coverage; cần khóa bán kính và gate coverage trên normal trước khi đọc public. Việc có metadata đủ chỉ chứng minh khả năng triển khai, chưa chứng minh gain.

## Nếu điểm yếu nằm ở biểu diễn đặc trưng

ReConPatch là cơ sở để thử **adapter nhỏ trên feature đã đóng băng**. Phương án riêng của dự án là tạo cặp cùng vị trí từ normal gốc và biến đổi gain vừa phải, đồng thời giữ quan hệ với các láng giềng normal khác. Cần một ablation chỉ đổi adapter, cùng bank và scorer, để biết lợi ích đến từ feature thay vì calibration.

Các cặp gain không được mặc định luôn hợp lệ: màu sắc hoặc tương phản có thể chính là lỗi cần phát hiện. Khóa mức gain bằng dữ liệu normal, đo riêng lỗi mảnh/ít tương phản bằng synthetic chưa dùng học, rồi đánh giá public một lần sau khi cấu hình đã chốt. Chia theo ảnh gốc; các phiên bản gain cùng ảnh thuộc cùng fold. Đây là adaptation đề xuất, không phải tuyên bố ReConPatch đã giải quyết illumination shift trên AD2.

## Nếu cần thay cách học decoder

Dinomaly2 xử lý tái tạo quá tốt cả bất thường bằng bottleneck có nhiễu và thiết kế attention/loss; phép recenter dùng CLS làm ngữ cảnh. Mã tham chiếu đã được pin tại revision **d03187ac76e167e81d4711dc0c4ae3bb0c8f5c17**. README ghi rõ đây là preview và có cấu hình khác bài. [Audit nguồn](../reports/studies/modal/native-normal-models/source-audit.json) lưu SHA của README, trainer, model và utility đã đọc.

Trainer tham chiếu có đánh giá test định kỳ và gọi `evaluation_batch(... resize_mask=256)`. Pipeline của dự án cần thay bằng checkpoint selection trên normal holdout và đánh giá native sau khi khóa checkpoint. Không dùng điểm test định kỳ để chọn epoch, không so điểm mask 256 với đối chứng native.

Model tham chiếu còn suy ra `side = int(sqrt(số patch))` để tạo lưới vuông, phù hợp với input vuông của nó. Nếu đưa nguyên frame sheet_metal 4:1 vào mà giữ phép reshape đó, lưới 264×66 của patch16 có thể thành 132×132 mà không báo lỗi kích thước. Cần truyền `(grid_h, grid_w)` thật vào decoder/map, hoặc dùng tile vuông rồi ghép bằng tọa độ và ownership native đã kiểm chứng. Đây là ràng buộc của bản thích nghi AD2, không phải lỗi của cấu hình vuông tham chiếu.

Đề xuất phép thử đầu tiên nhỏ hơn một bản triển khai Dinomaly2 đầy đủ: frozen encoder, bottleneck 512→128→512 có dropout, học tái tạo normal và dùng sai số cosine làm điểm. Dùng cache CNN hiện có, chia 48 ảnh fit/16 ảnh holdout, chọn checkpoint bằng loss normal holdout. Đây chỉ kiểm chứng giả thuyết bottleneck normal-only, chưa có attention hay CLS và không được đặt tên là tái lập Dinomaly2.

Nếu phép thử nhỏ có ích, mới mở rộng sang token DINO và attention. Với DINO, phải lấy và lưu CLS tương ứng từng ảnh/tile để thử recenter; feature hoặc map hiện tại không chứa đủ thông tin đó. Cần profile cửa sổ normal lớn nhất trước khi huấn luyện và phủ đủ cửa sổ khi chọn checkpoint/calibration.

## Phối hợp các nhánh sau khi có kết quả

1. **Nhánh chi tiết:** CNN native với scorer đã chứng minh tốt hơn trên cùng feature. Giữ ngân sách độ phân giải cho lỗi nhỏ thay vì thu toàn ảnh xuống hình vuông.
2. **Nhánh ngữ nghĩa:** DINO hiện tại làm đối chứng hữu ích. Chỉ đổi sang backbone/layer lớn hơn trong một thử nghiệm tách biệt; không gộp thay backbone với thay scorer rồi quy gain cho một yếu tố.
3. **Ngữ cảnh normal:** chỉ thêm truy hồi ảnh/vị trí nếu kiểm tra normal cho thấy layout ổn định; giữ đối chứng global retrieval để đo chi phí mất coverage.
4. **Hiệu chuẩn và ghép:** dùng normal ngoài bank, tách ảnh gốc, kiểm tra full frame. Bộ ghép có học cần điểm tính theo fold từ mọi supplier để tránh self-match; cache head hiện tại không được ghép thẳng với bank CNN cũ.

Không cần chạy tất cả cùng lúc. Một nhánh yếu trên toàn bộ tập có thể vẫn bổ sung tín hiệu, nhưng phải đăng ký phép kiểm chứng phần bổ sung đó trước khi thử nhiều công thức. Sau một vòng public âm tính, ưu tiên thay giả thuyết kỹ thuật thay vì tiếp tục quét tham số trên cùng tập.

## Khả năng dùng backbone lớn

Đã kiểm tra quyền truy cập [checkpoint DINOv3 ViT 7B chính thức](https://huggingface.co/facebook/dinov3-vit7b16-pretrain-lvd1689m), revision `b80367753773648a6793235ab9c65cdbb029506f`, bằng credential đang cấu hình. Cả config GET và HEAD shard đầu đều trả **HTTP 403**; chưa tải trọng số và chưa thuê GPU cho nhánh này. [Biên nhận kiểm tra](../reports/studies/modal/native-normal-models/dinov3-7b-access-probe.json) không chứa token. Nhánh tái lập RIIPS dùng checkpoint này cần quyền tải tương ứng trước khi profile; các hướng CNN/adapter hiện có vẫn thực hiện được độc lập.

Đã tìm được [bản chuyển đổi do timm phát hành](https://huggingface.co/timm/vit_7b_patch16_dinov3.lvd1689m), revision `b40f6c827cb02b13c7a23a76cf598489bb0f94e5`, trả HTTP 200 không cần token. File 26.864.183.416 byte có SHA `467c8d1d13fff6a2486dbd5fad1a47a1343fa68d4aa528dec373c441724fab56` đã được tải và kiểm trên CPU. Bản này có feature 4.096 chiều. Model card mô tả khác biệt ở zero QKV bias và RoPE periods; phép profile đăng ký lựa chọn periods làm tròn BF16 rồi giữ FP32. Không gọi đây là tái lập số học RIIPS khi chưa đối chiếu encoder.

Phép thử normal-only trên A100 80GB có trần **2,50 USD**: ảnh normal lớn nhất trong tập R3 đã chọn của mỗi category, giữ native và lưới chữ nhật, lấy hai block cuối, đo finite/VRAM/latency. Chưa fit PCA hoặc đánh giá accuracy. Khởi tạo lớp EVA được sửa bằng revision đã ghi nhận; trọng số và feature policy không đổi, reservation lần lỗi được cộng vào cùng trần.

Profile đã đạt: sheet_metal **2,303 giây, 14,311 GiB allocated**, wallplugs **2,679 giây, 14,533 GiB allocated**, giữ đúng lưới 66×264 và 128×153. [Báo cáo feasibility](../reports/30-dinov3-7b-native-feasibility.md) nêu giới hạn phép đo. Vòng accuracy hai category đã đăng ký riêng **2 USD**, dùng 64 normal/cat và PCA covariance theo luồng để tránh lưu toàn bộ token. Phương pháp cập nhật centered moments có cơ sở từ [báo cáo Sandia về covariance một lượt](https://www.sandia.gov/research/publications/details/formulas-for-robust-one-pass-parallel-computation-of-covariances-and-arbitr-2008-09-01/) và có kiểm tra đối chiếu hai lượt; đây chưa phải chứng minh bit-exact với implementation RIIPS.

Vòng accuracy đã hoàn tất và cả hai gate đã đạt. Phép bổ sung có giới hạn đạt **0,68850** trên sheet_metal và **0,71839** trên wallplugs, so với đối chứng **0,62110/0,62029**. Macro regular tăng **0,68355 → 0,73935**, shift tăng **0,61619 → 0,70261**. PCA7B riêng đạt macro **0,65837**; kết quả ủng hộ giữ thông tin retrieval cũ khi bổ sung residual7B, chưa tách được đóng góp nhân quả của từng thay đổi backbone, context, layer và lấy mẫu token.

Primary là phép thay nhánh, secondary là phép bổ sung; cả hai công thức đều có trong commit đăng ký trước query. Kết quả mạnh hơn của secondary chỉ đề cử nó làm primary ở vòng xác nhận mới, không đổi tên quyết định của vòng vừa chạy. Peak normal gồm fit/covariance khoảng **14,70/14,93 GiB** trên A100; chưa có phép đo tương ứng trên A10.

## Vòng xác nhận tám category tiếp theo

| Bước | Công việc cần khóa và kiểm tra | Điều kiện chuyển bước |
|---|---|---|
| Đối chứng và geometry | Kiểm lại baseline v6/LR2/các cache thật; giữ nguyên source lịch sử. Profile normal lớn nhất của các nhóm ngoài pilot; mở rộng nativeCNN bank nếu dùng cùng đối chứng R3 | SHA/ID/geometry đầy đủ; ghi rõ rice gate chưa đạt, không gọi baseline gần đúng là v6 |
| Khóa một ứng viên | Giữ chính công thức bonus0,1, clip3, gateB>=1; checkpoint revision/SHA, hai layer cuối, EV0,99, seed và danh sách normal. Primary của vòng mới là công thức secondary đã đăng ký ở pilot | Normal/covariance/VRAM gate qua trước khi đọc public mới; không chọn lại gain theo category |
| Đánh giá đủ tám nhóm | So AU-PRO@0,05 trên cùng ID; kiểm worst category, regular/shift; đo riêng SegF1/ClassF1 với mask/classification policy cố định | Macro gain>=0,015, worst>=-0,02, regular/shift macro không giảm; mask/classification có kiểm chứng riêng |
| Kiểm tra phát hành | So lại với map v6 thật, khóa artifact/recipe/calibration; chuẩn bị gói review và điều kiện đánh giá private | Không suy rank private từ hai nhóm public; chưa upload mới trong lượt nghiên cứu này |

Trần dự kiến cho vòng mở rộng là **12 USD** trên tài khoản còn ngân sách, sau khi đối chiếu ledger/số dư và profile geometry để chốt slot; **chưa khởi chạy hoặc đặt giữ**. Các nhóm ngoài pilot chỉ mở rộng độ bao phủ, không biến toàn bộ public đã dùng trước đây thành tập xác nhận độc lập. Ưu tiên vòng này trước khi thêm adapter hoặc decoder, để biết gain có lan sang các điểm yếu can/rice/fruit hay không.

## Điều kiện xác nhận cải thiện

Giữ nguyên v6 production trong các pilot. So sánh scorer, map fusion và mask policy riêng; AU-PRO tăng chưa có nghĩa SegF1/ClassF1 tăng. Ứng viên qua hai category vẫn cần đánh giá tám category, replay LR2/v6 thật và kiểm tra các capture của cùng vật thể theo nhóm. Historical rice gate vẫn thất bại và không được bỏ qua.

Trần đã đăng ký là **0,75 USD fit CPU + 2 USD query/evaluation**, **1,50 USD** whitened KNN, **2,50 USD** profile 7B và **2 USD** pilot map7B; tổng cap account 3 đạt **24/24 USD**. Đây là cap phân bổ, chi phí hoạt động được báo cáo riêng theo từng worker. Lần lỗi marker và lần lỗi khởi tạo EVA đều được giữ reservation trong trần tương ứng; các bản sửa có SHA và biên nhận. Các hướng adapter/decoder ở trên mới là kế hoạch nghiên cứu, chưa được chạy hoặc cấp thêm ngân sách trong vòng này.
