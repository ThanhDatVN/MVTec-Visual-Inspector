# R25–R26: ngữ cảnh CLS và bằng chứng theo vùng

Cập nhật 04/12/2026, Asia/Saigon. Hai phép thử tiếp nối R20, đăng ký trước khi chạy trong các commit `f4251db` và `cb928c4`. Tất cả điểm public là dữ liệu phát triển đã dùng lại. Production và lần nộp private giữ nguyên; historical rice M02 gate vẫn FAIL.

## R26: giảm báo giả, nhưng mất recall

Giữ nguyên từng mảng điểm F7 của R20, kiểm SHA, phát lại chính xác số đếm mask đối chứng trên đủ 8 category và 1.084 ảnh. Chỉ thêm một bước loại thành phần liên thông; không thêm pixel hoặc tính lại encoder. AU-PRO macro **0,6398199272** được kế thừa từ đúng các mảng điểm R20 đã kiểm SHA, không phải phép chấm scorer mới.

Ở độ phân giải làm việc của mask cũ, bằng chứng vùng là `sum(max(score / tau - 1, 0))`, với `tau` là ngưỡng pixel đã khóa của R20. Cutoff là bằng chứng vùng lớn nhất trên nửa validation normal dùng hiệu chuẩn. Giữ vùng khi bằng chứng lớn hơn cutoff; ảnh validation còn lại chỉ kiểm tra finite/subset/FPR. Không dùng nhãn lỗi public để chọn cutoff.

Phần giữ riêng này chỉ tách việc chọn **cutoff mới**. P95 và ngưỡng pixel R20 đã dùng toàn bộ validation normal trước đó, gồm cả phần giữ riêng. Vì vậy đây không phải holdout độc lập của toàn pipeline; normal gate chỉ kiểm tra cấu trúc và hành vi thực nghiệm, không xác nhận kiểm soát FPR.

| Chỉ số macro, 8 nhóm | R20 F7 | Lọc vùng | Chênh lệch |
|---|---:|---:|---:|
| SegF1 | 0,470773 | 0,502846 | +0,032073 |
| ClassF1 | 0,794180 | 0,750168 | −0,044012 |
| FPR ảnh normal | 1,000000 | 0,194949 | −0,805051 |
| SegF1 regular | 0,567273 | 0,586543 | +0,019270 |
| SegF1 shift | 0,462573 | 0,494443 | +0,031870 |

Paired bootstrap 10.000 lần, seed20261204, chia theo vật thể gốc và giữ các capture cùng nhau: CI95% chênh lệch SegF1 **[+0,001912; +0,051445]**; ClassF1 **[−0,101035; +0,000216]**. Đây là khoảng mô tả trên development; không phải CI cho private. SegF1 mới vẫn thấp hơn B cũ **0,520359**.

| Category | ΔSegF1 | ΔClassF1 | Recall ảnh lỗi sau lọc | FPR normal sau lọc |
|---|---:|---:|---:|---:|
| can | −0,002019 | −0,211362 | 0,477778 | 0,527778 |
| fabric | +0,022190 | +0,068293 | 0,755556 | 0,181818 |
| fruit_jelly | +0,043972 | −0,338624 | 0,350000 | 0,000000 |
| rice | +0,029637 | −0,035301 | 0,633333 | 0,000000 |
| sheet_metal | +0,022378 | −0,043643 | 0,722222 | 0,000000 |
| vial | +0,023854 | +0,113445 | 0,942857 | 0,000000 |
| wallplugs | +0,105128 | +0,015306 | 0,833333 | 0,516667 |
| walnuts | +0,011444 | +0,079787 | 0,866667 | 0,333333 |

Đối chứng phát hiện mọi ảnh lỗi nhưng cũng reject mọi ảnh normal, nên recall đối chứng bằng1 không có nghĩa classifier tốt. Sau lọc, riêng can chỉ phát hiện1/15 ảnh lỗi regular, trong khi shift2/3 vẫn phát hiện15/15 và báo giả12/12 ảnh normal. Đó là chẩn đoán sau xem kết quả; không dùng để chọn cutoff theo capture/category.

Gate đã đăng ký: macro SegF1, worst category, FPR, CI và regular/shift đều qua; **ClassF1 không qua**, nên tổng gate **FAIL**. Không ghép bộ lọc này vào production hoặc tự đổi yêu cầu chấp nhận. Kết quả cho thấy phải kiểm chứng quyết định ảnh và mask riêng; xóa vùng có thể cải thiện overlap nhưng làm mất ảnh lỗi.

Calibration có10–24 ảnh gốc/category, holdout có9–24; độ phân giải hữu hạn `1/(n_cal+1)` khoảng4,00–9,09%. Không thể tuyên bố FPR ảnh1%. Holdout normal FPR thấp cũng không bảo đảm FPR ở ánh sáng dịch chuyển: public shift còn22,21%, so với5,93% regular.

Nguồn: [cấu hình R26](../configs/experiments/modal/round4-component-mass-v1.json), [kết quả và paired counts](studies/modal/round4-component-mass/result.json), [receipt cuối](studies/modal/round4-component-mass/final-billing-and-apps.json).

## R25: PCA trừ CLS trên cùng H100

Đối chứng raw và ứng viên `patch - CLS` cùng7B, block38/39,64 normal/category, native rectangular grid, PCA F64 với99% explained variance. Fit, calibration và query của cả hai nhánh đều dùng đúng H100; không đưa PCA A100 sang H100. B là nguồn CNN+DINO đã khóa của R20. So sánh chính là `B + bonus(PCA_CLS)` với `B + bonus(PCA_raw)`, giữ bonus0,1/clip3/gateB>=1.

Smoke đã qua trên can/sheet_metal/wallplugs:5 prefix token, raw spatial features phát lại **sai số tối đa0** ở cả hai block, tensor finite, giữ đúng grid64×140,66×264,128×153; peak allocated18,09GiB. Backend ghi H10080GB, torch2.14.0+cu126, timm1.0.30, BF16 encoder/F64 PCA, TF32 tắt, deterministic bật và chính sách RoPE cố định. Các phép gain/local contrast chỉ là chẩn đoán; không dùng loss hoặc relative RMS để kết luận accuracy.

Đã hoàn tất trên426 ảnh public của3 nhóm; B phát lại đúng R20 ở cả all/regular/shift. Cả12 PCA fit (hai arm × hai layer × ba nhóm) qua gate trực chuẩn, probe residual0,25 và sai số energy. Fit/calibration/query cùng backend identity; không thay source sau launch.

| Category | Tổ hợp raw | Tổ hợp trừ CLS | ΔAU-PRO@0,05 |
|---|---:|---:|---:|
| can | 0,247603 | 0,219545 | −0,028058 |
| sheet_metal | 0,688594 | 0,580362 | −0,108232 |
| wallplugs | 0,718288 | 0,696252 | −0,022036 |
| **Macro** | **0,551495** | **0,498720** | **−0,052775** |

Macro regular **0,586924→0,537182** và shift **0,548586→0,498193** cùng giảm. SegF1 macro **0,200971→0,116015**, paired object-bootstrap CI95% chênh lệch **[−0,112052; −0,055413]**. ClassF1 cùng0,782213 và normal-image FPR cùng1,0. Primary gate và next-stage gate đều **FAIL**; không mở rộng phép trừ CLS hệ số1 hoặc quét hệ số theo public.

Riêng scorer PCA trừ CLS của sheet_metal giảm0,633851→0,152703; hiệu ứng không chỉ nằm ở mask threshold. Số chiều PCA cũng giảm ở can/sheet_metal, nhưng đó không phải chỉ báo chất lượng. Chưa cô lập được nguyên nhân suy giảm; kết quả chỉ bác bỏ cấu hình PCA đã đăng ký, không bác bỏ decoder CLS của bài gốc.

Điểm raw H100 trên3 nhóm là đối chứng của R25. R20 trên8 nhóm dùng A100; bảng này không chứng minh hai backend tương đương hoặc tạo điểm macro8 nhóm H100.

Nguồn: [cấu hình R25](../configs/experiments/modal/round4-cls-v1.json), [kết quả](studies/modal/round4-cls/result.json), [smoke](studies/modal/round4-cls/smoke.json), [receipt cuối](studies/modal/round4-cls/final-billing-and-apps.json).

Giả thuyết lấy cảm hứng từ vai trò CLS trong [Dinomaly2](https://arxiv.org/html/2510.17611v3). Đây chỉ là ablation CLS-conditioned PCA; không tái lập kiến trúc decoder, bottleneck hoặc objective của bài.

## Kiểm chứng và ngân sách

Hai cap đã đăng ký: R25 **5 USD**, R26 **0,8 USD**, account1. Trước chạy, gross workspace15,964419 USD; giữ thêm1 USD cho phần không đo và kiểm tổng dưới trần chính25 USD. Reservation là phần dự phòng, không phải chi phí đã tiêu.

R26: giữ0,709818 USD, worker active ước tính **0,045359 USD**, đủ16 attempt receipt, không reservation worker nào thiếu receipt. App đã stopped,0 task;5/5 source SHA qua. Ước tính này không gồm controller/startup/build/storage/egress và không phải hóa đơn.

R25: giữ4,916222 USD, worker active ước tính **2,082005 USD**, đủ10 attempt receipt, không reservation worker nào thiếu receipt. App đã stopped,0 task;9/9 source SHA qua. Tổng worker active hai phép thử **2,127364 USD**; không có attempt thất bại được ghi nhận. Snapshot gross workspace sau đóng R25 là18,425034 USD, gồm cả công việc cũ và có thể cập nhật trễ; không phải chi phí riêng vòng4.

[Kiểm kê đóng đợt account1](studies/modal/round4-account-closeout/account1.json) ghi cả hai app đã dừng,0 task, gross cập nhật18,435034 USD dưới trần25 USD. [Receipt kiểm chứng](studies/modal/round4-validation.json) lưu các lệnh kiểm tra và phạm vi kết luận.

13 kiểm thử cục bộ qua: component evidence, paired object bootstrap, streaming moments, numerical PCA/OAS, native geometry và fusion decisions. Các source worker đã khóa từ lúc launch. SHA baseline vẫn `191dfa0a995b26bc15cb4ef2b1657c432593324026ef2d2dcc9c1409a547695b`; không đổi `src/`, `configs/recipes/` hoặc baseline worker.

[Audit protocol](studies/modal/round4-protocol-audit.json) xác nhận64 normal train riêng với validation/test, ID validation không trùng ảnh gốc và14/14 source checks qua cho hai launch. [Tóm tắt số liệu có thể đọc bằng máy](studies/modal/round4-summary.json) và [script dựng báo cáo/biểu đồ](../scripts/report_round4.py) kiểm lại receipt, backend và các replay trước khi tổng hợp.

![So sánh CLS và bộ lọc vùng](figures/round4-cls-component.png)

## Hướng phát triển sau bằng chứng mới

1. **Giữ scorer và quyết định ảnh thành các đầu ra riêng.** R26 kiểm tra một bộ lọc scalar và thất bại gate ClassF1; không tiếp tục quét cutoff theo public này. Một nhánh quyết định ảnh mới phải dùng full-frame normal ngoài tập fit của mọi supplier, cùng các lỗi synthetic giữ cấu trúc/đa kích thước. Đăng ký trước cách tổng hợp score và điều kiện giữ recall; không suy classifier từ `mask.any()` mà không có kiểm chứng riêng.
2. **Hiệu chuẩn theo nhóm ảnh gốc và domain normal.** Thu normal dưới nhiều ánh sáng hoặc giữ nhóm ánh sáng riêng để đánh giá. Các biến thể gain/window của cùng ảnh không được đi qua hai fold. Chọn checkpoint/ngưỡng bằng normal holdout, báo hữu hạn mẫu; không gọi histogram patch là nhiều ảnh độc lập.
3. **Kiểm tra mô hình normal nhiều mode trên foundation features.** Local subspace K nhỏ cố định là giả thuyết kế tiếp khi global PCA nhận nhầm bề mặt; cần đối chứng cùng7B/H100/token pool và coverage normal trước public. Đây là thiết kế chưa chạy; kết quả local PCA CNN R8 đã thất bại nên không được dùng làm bằng chứng ủng hộ. Cơ chế tham khảo [LocalSubspaceAD](https://arxiv.org/html/2611.32424v1).
4. **Decoder có tương tác patch cần protocol riêng.** R19 chỉ kiểm MLP CNN, R25 chỉ kiểm CLS subtraction. Nếu thử noisy bottleneck/spatial attention, phải truyền grid chữ nhật, chọn checkpoint bằng normal, kiểm full-frame false positive và giữ các cặp gain/local contrast như hai chẩn đoán khác nhau. Không chọn epoch bằng test như trainer tham chiếu.

Các hướng trên là đề xuất cần đăng ký thành phép thử mới, chưa được cấp reservation hoặc chạy trong báo cáo này. Không suy thứ hạng top100 từ các điểm phát triển này; chưa có phép so sánh với cache v6/LR2 lịch sử thực.

## Hai nguồn mới cho lượt thử tiếp theo

[TRAC-AD, 24/11/2026](https://www.mdpi.com/2079-9292/15/23/5488) học không gian đáp ứng photometric từ normal, giữ reference được truy hồi ở feature gốc rồi sửa residual ở layer sâu nhất. Bài báo có gain native TESTpub khoảng0,90 điểm AU-PRO@0,05 nhưng cũng có regression theo category/AP/F1; mã triển khai chỉ được cung cấp theo yêu cầu. Đây là lý do thử một nhánh residual có đối chứng; không phải bằng chứng để phục hồi adapter R18.

Suy luận cho dự án: đối chứng dùng cùng bank, feature và chỉ số nearest neighbor; ứng viên chỉ đổi chuẩn residual, với basis fit từ normal riêng. Giữ các layer còn lại và kiểm mất độ nhạy với thay đổi cục bộ trước public. Các scoremap vô hướng hiện tại không đủ khôi phục hướng residual; phải dự trù một lượt trích feature mới, không giả định ghép được chỉ từ cache map.

[HiFRA-AD, 17/11/2026](https://www.mdpi.com/2073-8994/18/11/1922) kết hợp biến thiên trên token grid với chấm lại4 vùng và hiệu chuẩn cập nhật điểm không âm. Kết quả AD2 dùng **AU-PRO@0,30**, không so trực tiếp với @0,05 của dự án.

Suy luận cho dự án: phép thử vùng độ phân giải cao phải có đối chứng cùng ngân sách crop và giữ tọa độ native. Tách tác dụng re-encoding khỏi tác dụng phép ghép; khóa4 vùng/thuật toán chọn vùng bằng normal trước khi chấm public. Đây là giả thuyết tăng độ phân giải hiệu dụng cho lỗi nhỏ, chưa được kiểm chứng và không đồng nhất với morphology R1 hoặc hiệu chỉnh score toàn ảnh E22 đã thất bại. [Audit nguồn](studies/modal/round4-literature-audit.json) lưu phạm vi tra cứu và giới hạn so sánh.

R20/R25 đã encode native, nên crop ở tỉ lệ1:1 chỉ đổi ngữ cảnh, không tăng số pixel trên mỗi patch. Một phép thử tăng độ phân giải phải đăng ký riêng tỉ lệ lấy mẫu và token/latency budget, có đối chứng crop1:1; không gán gain từ đổi context cho tăng resolution. Upsampling cũng không tạo thêm thông tin cảm biến. Có thể ưu tiên nhánh feature có stride nhỏ để giữ chi tiết, nhưng đó tiếp tục là một ablation cần đo.
