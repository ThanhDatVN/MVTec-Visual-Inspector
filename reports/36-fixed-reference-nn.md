# Kiểm chứng nearest neighbor 7B với reference cố định

R30 đăng ký ngày04/12/2026, Asia/Saigon, tiếp theo R29. Kiểm trực tiếp residual nearest-neighbor trước khi ghép vào B; có PCA H100 độc lập làm quality anchor. Hai nhóm development cũ sheet_metal/wallplugs, một seed; không xác nhận private rank.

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
