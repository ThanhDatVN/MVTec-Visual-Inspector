# Kiểm chứng nearest neighbor 7B với reference cố định

R30 đăng ký ngày04/12/2026, Asia/Saigon, tiếp theo R29. Kiểm trực tiếp residual nearest-neighbor trước khi ghép vào B; có PCA H100 độc lập làm quality anchor. Hai nhóm development cũ sheet_metal/wallplugs, một seed; không xác nhận private rank.

**Đã đóng R30/R30b/R31.** Projection bị loại ở normal proxy; raw NN riêng cũng FAIL, macro AU-PRO0,527664 so PCA0,658340. Không mở fusion hoặc full tám nhóm cho cấu hình này. Cả ba app stopped/0 task; tổng worker active estimate2,100786 USD, không phải hóa đơn.

## Cấu hình và đối chứng

Checkpoint7B và native grids giữ nguyên. Mỗi layer38/39 được chuẩn hóa L2 float32; bank lấy256 point/ảnh từ64 normal gốc, tổng16.384 point có ID/vị trí chung. Query chọn nearest index bằng Euclidean exhaustive F64 trong feature fused gốc. Index đó dùng cho cả hai layer và mọi nhánh; không truy hồi lại sau chiếu.

Ba nhánh NN: raw mean residual norm, directional sửa riêng residual sâu nhất, scalar giảm đều sâu nhất theo energy ratio fit trên normal. Basis64 hướng fit từ chênh lệch UNIT features của16 train normals qua gain0,8/1,2/gradient/bóng mềm; không chiếu qua PCA trước khi fit. NN maps dùng sigma4 native, trong khi PCA anchor giữ đường sigma0 cũ. Các nhánh NN dùng chung normal raw-NN P95.

Normal proxy giống R29:4 validation images ngoài fit/category, retained illumination energy≤0,8 và retained local-contrast energy≥0,8. Proxy local chiếm4% diện tích, không chứng minh độ nhạy lỗi cực nhỏ. Mọi nhóm cần qua trước public.

Gate directional vs raw NN: macro+0,01, worst−0,01, regular/shift không giảm; directional hơn scalar≥0,003. Đồng thời so PCA anchor: macro không thấp hơn, worst≥−0,02 và regular/shift không giảm. Không dùng relative gain trên baseline NN yếu để tự ghép B. Không có fusion hoặc mask policy mới trong study.

## PCA anchor và tài khoản

Đã chuyển107.211.541 byte raw PCA weights và4 normal map probes từ account1 sang account3, qua các launcher riêng. Mảng raw sao chép nguyên giá trị; file SHA và metadata được ghi lại. Không chuyển RGB hoặc credentials, không commit NPZ. Preflight cloud đọc lại toàn bộ SHA reference trước GPU. Cùng H100 backend phải qua smoke, normal P95 replay≤1e−6 và public PCA AU-PRO replay≤1e−10; không dùng A100 PCA như H100 anchor.

[Bridge reference](studies/modal/round7-reference/reference.json), [transfer receipt](studies/modal/round7-reference/transfer.json), [config](../configs/experiments/modal/round7-nn-v1.json). PCA fit dùng tất cả native patch; NN dùng bank16.384 point. Hai mô hình cùng encoder/normal images nhưng khác ngân sách token; anchor là kiểm chất lượng, không cô lập riêng tác dụng của sampling.

Account3 gross trước chuẩn bị7,025818 USD. Cap mới5 USD; thêm2 USD dự phòng legacy/overhead, giữ dưới main cap25 USD. Các timeout cap cũ đã kết thúc không phải công việc đang chờ chạy; ledger cũ và reservation chưa có receipt vẫn được giữ, không mặc định chi phí bằng0. Kiểm không còn task MVI cũ trước launch.

## Phạm vi bài báo

[TRAC-AD](https://www.mdpi.com/2079-9292/15/23/5488) giữ reference gốc rồi sửa residual layer sâu. R30 giữ cơ chế NN đó, nhưng dùng7B/hai layer/native frame/four transforms/rank64; không tái lập hệ DINOv2 bốn layer, multiscale hoặc parallel-analysis của bài.

Các kiểm thử cục bộ bao gồm trường hợp layer sâu thích point khác nhưng vẫn buộc giữ index fused chung, projector rỗng/đầy đủ và scalar identity. Preflight/smoke kiểm bank head kích thước thật và exact PCA reference trước fit. Production, recipe, baseline và private submission giữ nguyên; rice M02 gate vẫn FAIL.

## Phân biệt cold start và throughput

Lượt R30 gốc dừng trước fit/public ở gate thời gian: chỉ frame đầu sheet_metal mất3,4845s, vượt3,2s; ba probe sau lần lượt1,3754/1,6219/1,6388s. Toàn bộ8 layer-map replay error bằng0, peak14,996GiB; preflight kiểm SHA của6 file reference và đủ444 đường dẫn RGB. Đây là dừng engineering profile, chưa đánh giá chất lượng NN.

Giữ nguyên app/result/ledger/receipt gốc. Revision **R30b** chạy một pass normal đầy đủ để warm-up, sau đó đúng một pass đo lại cả4 probe; ngưỡng maximum3,2s giữ nguyên, không chọn tốt nhất qua nhiều lần. Cold timings vẫn lưu riêng và nằm trong timeout/startup reserve. Numerical compute/evaluate, bank, rank, proxy và quality gates không đổi. [Audit AST và lịch sử](studies/modal/round7-profile-recovery.json) kiểm các wrapper/controller cùng AST; [cấu hình revision](../configs/experiments/modal/round7-nn-warm-v1.json) chỉ đổi stage và policy đo cold/warm.

Lượt gốc đã stopped,0 task; các slot chưa bắt đầu vẫn giữ trong ledger và không tái dùng. Revision có directory/call/cap riêng; ngân sách dựa trên gross mới, cap5 USD và reserve2 USD, gồm đối chiếu chi phí cũ. Không sửa kết quả gốc thành PASS.

Trước khi đọc kết quả normal R30b, đăng ký thêm [phép thử raw-only có điều kiện](../configs/experiments/modal/round7-nn-baseline-v1.json): nếu projection fail proxy nhưng bank/calibration hợp lệ, dừng R30b rồi kiểm riêng raw NN so PCA, cap2,40 USD. Phép này không tính directional/scalar trên public và không bỏ gate của candidate đã bị loại. Chưa kích hoạt hoặc cấp reservation tại thời điểm đăng ký; nó tách giá trị của kiến trúc NN khỏi giá trị của phép chiếu.

## Kết quả normal và phép thử kiến trúc raw NN

R30b qua smoke sau warm-up: bốn probe1,4003/1,3913/1,6611/1,6760s, giữ gate maximum3,2s; tám layer-map RMS bằng0. Hai ngân hàng16.384 point và calibration hoàn thành, PCA normal P95 replay lỗi tương đối0 ở cả sáu giá trị. Tuy nhiên phép chiếu **FAIL** ở cả hai nhóm:

| Nhóm | Năng lượng ánh sáng còn lại, yêu cầu ≤0,8 | Tín hiệu local còn lại, yêu cầu ≥0,8 | Raw NN P95 |
|---|---:|---:|---:|
| sheet_metal | 0,403946 | 0,362356 | 0,361884 |
| wallplugs | 0,340109 | 0,341853 | 0,493069 |

Projection loại được ánh sáng nhưng cũng loại phần lớn tín hiệu local proxy, nên không đạt điều kiện bảo toàn tín hiệu. Proxy này không phải lỗi thật và chưa xác định AU-PRO, nhưng đủ để dừng candidate theo đăng ký. Không giảm rank hoặc đổi ngưỡng sau khi thấy kết quả. R30b đóng tại `stopped_normal_gate`, public chưa được mở,13 source checks PASS, app stopped/0 task. Worker active estimate1,049861 USD; bốn public/score slot chưa bắt đầu vẫn nằm trong ledger, không phải attempt thất bại.

Điều kiện R31 đã thỏa. [Worker raw-only](../scripts/modal_round7_baseline.py) dùng nguyên ngân hàng, ID, P95 và PCA anchor của R30b. Scorer riêng chỉ tính residual norm hai layer, không đọc member `response` trong NPZ. Hai normal maps/group phải khớp RMS≤1e−5 và index hoàn toàn giống trước public. Hai nhánh public duy nhất là raw NN/PCA, không tính directional hoặc scalar bị loại. Gate raw NN so PCA: macro+0,015, worst≥−0,02, regular/shift không giảm. Timeout120s/replay,600s/public,600s/score; mỗi stage tối đa hai worker, không retry, cap2,40 USD riêng. Đây là phép thử kiến trúc đã đăng ký trước, chưa phải quyết định ghép vào B.

## Sửa cơ chế trước khi thử thêm hệ số

Với basis trực chuẩn cố định, thay phép loại hoàn toàn bằng `M=I−aUUᵀ`, `0≤a≤1`, cho retained-energy chính xác `r(a)=1−(2a−a²)(1−r(1))`. Công thức cũng đúng cho trung bình các tỷ số proxy hiện tại. [Phân tích không cần GPU](studies/modal/round7-shrink-feasibility.json) và kiểm thử hình học độc lập cho thấy:

- `sheet_metal`: illumination đòi `k=2a−a²≥0,335540`, trong khi local đòi `k≤0,313654`; không tồn tại hệ số thỏa cả hai. Giữ local ở0,8 thì illumination tốt nhất chỉ còn0,813045, vẫn fail.
- `wallplugs`: chỉ còn khoảng `a∈[0,165183;0,165664]`, rất hẹp và chưa được xác nhận ngoài các proxy đã dùng.

Vì vậy không mở một lượt GPU chỉ để sweep uniform shrink trên cùng basis. Kết luận giới hạn cho các proxy, basis và ngưỡng hiện tại; không phải định lý về anomaly accuracy hoặc mọi dạng projection.

Giả thuyết sửa tiếp theo là **attenuation theo từng hướng với ràng buộc local**. Giữ bank và reference NN cố định; cache năng lượng của từng hệ số `δᵀu_j` trên normal photometric và normal local perturbations. Chọn `k_j∈[0,1]` để giảm illumination, đồng thời chặn tổng năng lượng local bị mất≤20%; suy ra `a_j=1−sqrt(1−k_j)`. Đây là bài toán tuyến tính theo `k_j`, không cần train encoder hoặc chạy lại public để chọn tham số. Cần tách original dùng fit/đánh giá, có nhiều kích thước local thay vì chỉ vùng4%, và dừng nếu holdout normal không đồng thời đạt hai gate. Nếu vượt normal, mới đăng ký đối chứng raw/scalar/PCA và chấm một lần. Đây là đề xuất mới của dự án, **chưa triển khai hoặc kiểm chứng**; các tổng năng lượng hiện tại chưa đủ để giải bài toán theo hướng.

Nhánh kiến trúc thay thế vẫn là reconstruction có context. [Dinomaly2](https://arxiv.org/html/2510.17611v3) kết hợp noisy bottleneck, linear attention và reconstruction theo nhóm layer. Muốn kiểm chứng ở đây phải triển khai decoder và quy trình normal tương ứng; trừ CLS đơn lẻ (R25) hay MLP dropout512 (R19) không đại diện cho toàn bộ kiến trúc đó. Các benchmark và metric của bài không chứng minh được thứ hạng AD2 của dự án. Ưu tiên sau R31 phải dựa trên kết quả raw NN/PCA, runtime và cache khả dụng; không ghép thêm nhánh chỉ vì đã có thêm tài khoản.

## Kết quả R31: raw NN chưa đủ mạnh

Đã chấm114 ảnh sheet_metal và150 ảnh wallplugs. Bốn normal raw-NN maps replay RMS0, nearest index trùng hoàn toàn. PCA anchor tái lập chính xác cả sáu AU-PRO all/regular/shift của R25. Hash index lưu trữ được kiểm lại cho toàn bộ264 ảnh; public chỉ có raw NN/PCA.

| AU-PRO@FPR0,05 | PCA anchor | Raw NN | Chênh NN−PCA |
|---|---:|---:|---:|
| sheet_metal | 0,633851 | 0,452986 | −0,180865 |
| wallplugs | 0,682830 | 0,602342 | −0,080488 |
| Macro all | 0,658340 | 0,527664 | −0,130677 |
| Macro regular | 0,685900 | 0,540506 | −0,145394 |
| Macro shift | 0,656551 | 0,525856 | −0,130695 |

Macro, worst-category và regular/shift đều **FAIL**; chỉ replay/control checks PASS. Không ghép B hoặc giữ riêng category thắng vì cả hai đều giảm. Kết quả giới hạn cho adaptation7B/two-last-layers/unit-bank16k/sigma4 này. PCA khác normalization, số token fit và sigma, nên chưa cô lập được từng nguyên nhân; không suy rộng rằng mọi nearest-neighbor hoặc cấu hình TRAC gốc đều thất bại. Không có phép đo SegF1/ClassF1 mới.

[R31 result](studies/modal/round7-nn-baseline/result.json), [summary máy đọc](studies/modal/round7-summary.json), [normal replay sheet_metal](studies/modal/round7-nn-baseline/sheet_metal/replay.json), [normal replay wallplugs](studies/modal/round7-nn-baseline/wallplugs/replay.json).

![Normal safety proxy và raw NN/PCA public](figures/round7-fixed-reference-nn.png)

## Chi phí và kiểm chứng cuối

| Study | Cap USD | Reservation giữ trong ledger USD | Worker active estimate USD | Slot chưa khởi chạy |
|---|---:|---:|---:|---:|
| R30 cold profile stop | 5,00 | 4,141108 | 0,049493 | 6 |
| R30b normal proxy stop | 5,00 | 4,141108 | 1,049861 | 4 |
| R31 raw architecture | 2,40 | 2,352595 | 1,001431 | 0 |

Tổng worker active estimate **2,100786 USD**;13 worker attempts hoàn thành, không runtime failure hoặc started reservation thiếu receipt. Gate chất lượng FAIL khác với lỗi thực thi. Mười slot preallocated chưa bắt đầu được giữ nguyên, không tính thành attempt đã trả tiền. Estimate không gồm controller/startup/build/storage/egress và không phải hóa đơn. Cap/reservation không đồng nghĩa với chi phí đã dùng.

[Account3 closeout](studies/modal/round7-account-closeout/account3.json) xác nhận0 visible active MVI task và cả ba owned app stopped. Gross workspace cộng dồn9,565913 USD; meter có thể trễ/điều chỉnh, không lấy chênh lệch làm chi phí riêng study. Dự phòng legacy/overhead2 USD và các ledger cũ vẫn giữ nguyên. Source audits lần lượt12/12,13/13,15/15 PASS.

[Local validation](studies/modal/round7-local-validation.json) ghi14 test PASS. [Audit cloud/metadata](studies/modal/round7-validation.json) kiểm identity, calibration, replay và shutdown. Ruff, JSON và SVG parse qua; PNG đã xem. Bốn raw normal maps và fixture CUDA kiểm scorer mới; không tuyên bố chạy Torch local. Production/recipe/baseline không đổi so `adbfed7`; baseline SHA vẫn `191dfa0a995b26bc15cb4ef2b1657c432593324026ef2d2dcc9c1409a547695b`. Không upload private, thay recipe hoặc xác nhận top100. Rice M02 gate vẫn FAIL.

## Ưu tiên phát triển sau kết quả này

Giữ gói R28: continuous map F7 và mask B có provenance riêng. Raw global PCA tiếp tục là đối chứng standalone mạnh hơn adaptation NN vừa thử. Hạ ưu tiên attenuation theo hướng ở trên: nó cần sửa normal safety nhưng hiện chưa có nền NN đủ mạnh để biện minh cho mở rộng public. Không dành thêm ngân sách quét rank, strength hoặc fusion cho cấu hình hiện tại.

Hướng tiếp theo đáng kiểm là **decoder reconstruction có context trên nhiều tầng teacher**, theo một adaptation được đăng ký riêng. Các bước cần thiết trước lượt public tiếp theo:

1. Pin code/weights/preprocessing của kiến trúc tham chiếu; chọn các layer cách nhau trước khi xem điểm, thay vì chỉ hai layer cuối kề nhau. Khóa projection/channel budget và ghi rõ khác biệt với bài gốc.
2. Normal-only smoke trên hai kích thước native lớn nhất: kiểm full-frame forward/backward, memory/time, số token và khả năng tránh identity mapping. Đo runtime rồi mới đặt cap train; không cấp ngân sách từ dự toán chưa profile.
3. Cache feature normal theo original và context, tách original train/chọn checkpoint/calibration. Normal loss phải phủ toàn ảnh; thêm cửa sổ không được vô tình tăng tỷ lệ normal so với synthetic. Không chọn checkpoint bằng public.
4. Đối chứng decoder tuyến tính/MLP và reconstruction có attention trên cùng feature, dữ liệu và dung lượng phù hợp. So thêm với raw PCA/F7 thật; cải thiện một head yếu không đủ. Threshold và mask phải có protocol riêng, không suy ClassF1 từ score image độc lập với mask server.
5. Khóa checkpoint rồi chấm development một lần. Chỉ mở tám nhóm nếu vượt đối chứng mạnh và safeguards theo category/regular/shift. Sau đó mới cân nhắc private theo quyền và quy trình hiện có.

Đây là kế hoạch tiếp theo **chưa train hoặc cấp reservation**, không phải mô hình đã cải thiện. Cần xác nhận độc lập ngoài hai category/public đã dùng nhiều lần trước khi suy ra lợi ích bền vững.
