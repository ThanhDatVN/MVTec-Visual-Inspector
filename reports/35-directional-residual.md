# Kiểm chứng hiệu chỉnh residual ánh sáng

R29 đăng ký ngày04/12/2026, Asia/Saigon. Giữ PCA global7B sau khi local K4 thất bại; kiểm tra loại hướng biến thiên photometric khỏi residual block39, đồng thời giữ block38 và mask B của R28. Thử trên hai nhóm development cũ sheet_metal/wallplugs; không suy thứ hạng private.

## Ba nhánh và điều kiện chấp nhận

1. Raw: giữ toàn bộ residual PCA, P95 và bonus R25/R20.
2. Directional: `r -> r - (r@U)@U.T` chỉ tại block39. U là64 eigenvector đầu của covariance centered F64 trên các chênh lệch residual photometric của16 normal train, chọn mỗi ảnh thứ tư trong fixed64. Mỗi ảnh dùng cùng256 vị trí qua gain0,8/gain1,2/gradient/bóng mềm.
3. Scalar: giảm đều năng lượng residual block39 bằng tỉ số energy directional/raw ước lượng trên validation normal, với trọng số ảnh bằng nhau. Các nhánh giữ thang P95 raw, tránh chuẩn hóa riêng làm triệt tiêu scalar control.

H100/checkpoint/native grid/PCA mean và basis giữ cùng R25; kiểm phát lại map raw, backend identity, U trực chuẩn và U trực giao PCA. Trước public,4 normal validation ngoài tập fit được dùng để kiểm: retained energy dưới4 biến đổi ánh sáng≤0,8, còn retained energy của thay đổi tương phản ở vùng giữa ảnh≥0,8, tính trung bình theo cấu hình đã khóa. Đây là proxy, không phải recall lỗi thật. Mọi nhóm cần qua trước public; nếu fail, dừng toàn bộ nhánh public và giữ reservation chưa chạy để kiểm toán.

Primary: directional hơn raw≥0,01 macro AU-PRO, worst≥−0,01, regular/shift không giảm. Đồng thời directional phải hơn scalar≥0,003 macro để quy lợi ích cho hướng đã học. Mọi nhánh dùng cùng mask B từ R28, không nhận cải thiện ClassF1 từ thay mask. Không chọn lại rank, strength hay threshold bằng public.

## Phạm vi kỹ thuật

[TRAC-AD](https://www.mdpi.com/2079-9292/15/23/5488) giữ reference NN được chọn ở feature gốc và hiệu chỉnh hướng residual của layer sâu. Bản này kiểm nguyên lý fixed-reference trên residual của affine PCA, dùng7B và4 biến đổi cố định. Không tái lập DINOv2 nearest-neighbor/multiscale/seven-family/parallel-analysis của bài. Khác adapter R18: không học phép biến đổi query/bank hoặc ép mọi feature invariant. Khác CLS R25: không trừ token ngữ cảnh khỏi feature.

## Tài nguyên

Cap3,40 USD account1; gross trước đăng ký20,475253 USD. Cộng cap và1 USD dự phòng dưới trần chính25 USD. Smoke300s, hai normal400s, hai public500s, hai CPU metric600s; mỗi slot cộng30s dự phòng. Chỉ launcher env nạp tài khoản được chọn. Worker không retry slot đã bắt đầu; source đóng băng từ launch. Production/recipe/baseline và private submission giữ nguyên, rice M02 gate vẫn FAIL.

Đăng ký nguồn/cấu hình trong commit `31efe94`;10 kiểm thử local và Ruff qua trước launch. Planned reservations3,280165 USD, thấp hơn cap3,40 USD. Worker số học đóng băng từ launch.

## Normal gates

Smoke đã qua trên H10080GB: sai số map raw bằng0 ở cả hai layer của mỗi ảnh normal, native grids66×264 và128×153 được giữ nguyên; peak14,588GiB. Fixture Torch loại hai hướng đầu của vector `[3,4,2,1]` và giữ đúng năng lượng5 của phần trực giao.

Mỗi category fit64 hướng từ16.384 vector response. Tỉ lệ covariance response được giữ là37,03% ở sheet_metal và38,57% ở wallplugs. Sai số U trực chuẩn≤3,78e−15 và overlap với basis PCA cũ≤7,50e−15. Đây là numerical checks, không phải metric phát hiện lỗi.

| Normal diagnostic | sheet_metal | wallplugs |
|---|---:|---:|
| Mean retained illumination-response energy, cần≤0,8 | 0,758381 | 0,704631 |
| Mean retained local-contrast energy, cần≥0,8 | 0,959941 | 0,905044 |
| Scalar alpha², fit trên normal original | 0,954083 | 0,961022 |
| Normal raw-map replay RMS tối đa | 0 | 0 |
| Normal query records | 19 | 33 |
| Peak VRAM GiB, fit+normal | 14,759 | 15,031 |

Cả hai category qua gate trước public. Có4 ảnh diagnostic/category, giữ riêng khỏi tập fit U và PCA; chúng vẫn thuộc validation đã dùng để fit thang raw R25 và scalar alpha². Đây không phải holdout toàn pipeline hoặc chứng minh FPR ngoài domain.

Mức giảm năng lượng là trung bình qua bốn view/probe; không phải mọi loại ánh sáng đều giảm ít nhất20%. Ở các probe này, gradient/bóng mềm được giảm mạnh hơn gain đều. Local contrast dùng vùng giữa ảnh20%×20% (4% diện tích), không mô phỏng lỗi vài pixel. Chỉ số này kiểm tránh xóa toàn bộ phản ứng local, chưa chứng minh recall lỗi nhỏ hoặc accuracy.

## Kết quả public

Đã chấm đủ264 ảnh public. Từng map raw H100 phát lại sai số0; AU-PRO raw ở all/regular/shift phát lại R25 chính xác. Cả directional và scalar không làm tăng score PCA tại bất kỳ pixel nào trong tolerance1e−5. Điều này không tự bảo đảm AU-PRO tăng vì metric phụ thuộc thứ tự điểm giữa vùng lỗi và vùng normal.

| AU-PRO@0,05 của tổ hợp có giới hạn | Raw | Directional | Scalar |
|---|---:|---:|---:|
| sheet_metal | 0,688594 | 0,689520 | 0,688799 |
| wallplugs | 0,718288 | 0,719215 | 0,717585 |
| Macro all | 0,703441 | 0,704367 | 0,703192 |
| Macro regular | 0,739178 | 0,739038 | 0,738728 |
| Macro shift | 0,702663 | 0,703575 | 0,702466 |

Directional hơn raw **+0,000926** (~0,093 điểm phần trăm), hơn scalar **+0,001175** (~0,117 điểm phần trăm). Cả hai category có point gain nhưng macro chưa đạt+0,01; regular giảm0,000140. Chênh lệch so scalar chưa đạt+0,003. **Primary và directionality gate đều FAIL.** Không mở rộng hoặc chọn rank/strength mới từ kết quả này.

Các point gain nhỏ này trên một seed và public dùng lại không chứng minh lợi ích ổn định hoặc private rank. Các mask vẫn là B từ R28, đã pin SHA receipt và phát lại metadata với R20; không có cải thiện SegF1/ClassF1 mới từ R29. Gate normal thành công nhưng gain public rất nhỏ, nên không dùng proxy illumination/local để thay thế đánh giá lỗi thật.

[Kết quả R29](studies/modal/round6-response/result.json), [smoke](studies/modal/round6-response/smoke.json), [tóm tắt máy đọc](studies/modal/round6-summary.json).

![Normal proxy và đối chứng public](figures/round6-response.png)

## Kiểm chứng và chi phí cuối

[Receipt cuối](studies/modal/round6-response/final-billing-and-apps.json) xác nhận app stopped,0 task;13/13 source checks qua. Cap3,40 USD, held3,280165 USD; đủ7 worker attempt receipt, không attempt lỗi hoặc reservation worker thiếu receipt. Worker active ước tính **1,563408 USD**, không gồm controller/startup/build/storage/egress và không phải hóa đơn.

[Kiểm kê account1](studies/modal/round6-account-closeout.json) ghi0 task MVI đang hoạt động, gross workspace22,265317 USD dưới trần25 USD. Đây là meter cộng dồn công việc cũ, có thể cập nhật trễ/điều chỉnh; không lấy chênh lệch làm chi phí riêng R29.

[Audit kiểm chứng](studies/modal/round6-validation.json) lưu kiểm tra source, train/validation identities, frozen scales, scalar energy fit, inherited masks và replay. 10 test local, Ruff và fixture Torch qua; JSON/SVG đã parse, PNG đã xem. Production/recipe/baseline và private submission giữ nguyên; rice M02 gate vẫn FAIL.

## Phép thử tiếp theo cần cô lập reference

Giữ gói R28 và raw global PCA; chưa đưa R29 vào production. R29 kiểm residual của affine PCA và chỉ thay bonus có giới hạn trên B. Gain nhỏ không cho phép kết luận projection sẽ thất bại trên residual nearest-neighbor như bài gốc, cũng không chứng minh bonus B là nguyên nhân gây giới hạn.

Đề xuất tiếp theo là **7B nearest-neighbor với reference chung cố định**, chấm standalone trước khi ghép B:

1. Bank cân bằng256 token/ảnh ×64 normal, cùng point ID ở block38/39; truy hồi bằng feature fused nguyên bản và dùng cùng nearest index cho mọi arm.
2. So raw residual hai layer, chỉ hiệu chỉnh residual layer39 bằng basis normal photometric, và scalar control cùng normal energy. Không thay query/bank để chọn lại reference sau chiếu.
3. Giữ validation ngoài fit, proxy local nhiều kích thước và full-frame replay trước public. Ngoài paired gain so raw NN, ứng viên cần không dưới global PCA standalone để tránh lặp bài học R18/R19: cải thiện một đối chứng yếu chưa đủ để ghép.
4. Đăng ký lại rank selection, transform family, normalization, seed và cap trước chạy. Cache map hiện tại không chứa token/reference, nên cần trích feature mới; ưu tiên tài khoản có checkpoint/data sẵn sau khi kiểm lại ledger và gross. Không tự dùng tiếp cap R29 đã đóng.

Đây là kế hoạch chưa chạy/cấp reservation, không tuyên bố tái lập TRAC-AD đầy đủ. Không có private upload hoặc bằng chứng top100 từ lượt này.
