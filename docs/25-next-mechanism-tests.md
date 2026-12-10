# Hướng nghiên cứu sau công thức sum10 đã khóa

07/12/2026, Asia/Saigon. Phân tích bổ sung trong lúc full inference chạy. Không thay đổi weights, seed, normalization, công thức hay mask của bản nộp hiện tại. Không mở nhãn hoặc đánh giá chất lượng private.

## Bằng chứng mới từ public

`scripts/public_region_diagnostics.py` đọc đúng ba public pack đã qua SHA và cùng công thức đã kiểm chứng. GT public được kiểm tra SHA. Chỉ thống kê hình học và phần điểm tăng; không sweep threshold hoặc chọn công thức mới. [Kết quả máy đọc](../reports/studies/modal/public-region-diagnostics.json).

| Nhóm | Vùng lỗi ở các lần chụp public | Diện tích trung vị, pixel | Vùng có diện tích ≤256 pixel | Vùng không pixel nào được tăng điểm |
|---|---:|---:|---:|---:|
| can | 96 | 121,5 | 78 | 39 |
| fabric | 192 | 157 | 108 | 10 |
| fruit_jelly | 228 | 687 | 60 | 56 |
| rice | 120 | 5.200,5 | 6 | 15 |
| sheet_metal | 450 | 876 | 30 | 11 |
| vial | 175 | 14.082 | 14 | 0 |
| wallplugs | 90 | 1.928 | 6 | 0 |
| walnuts | 264 | 5.527,5 | 6 | 1 |

Các vùng dùng connected components 8-neighbor ở kích thước gốc. Đây là số vùng qua các lần chụp, có cùng vật thể dưới nhiều điều kiện sáng; không phải số mẫu độc lập. Diện tích ≤16×16 chỉ là so sánh hình học với patch16 của teacher, không chứng minh feature không nhìn thấy lỗi. Không pixel nào tăng điểm cũng không đồng nghĩa bỏ sót tại một operating point.

`can` vẫn chỉ đạt AU-PRO0,2803 dù tăng từ0,2475. Có78/96 vùng nhỏ và39/96 vùng không nhận phần tăng điểm. Trong16 vùng regular,7 vùng không nhận tăng; trong80 vùng shift,32 vùng không nhận tăng. Native B≥1 không bao phủ pixel nào ở36/96 vùng. Chỉ số cuối là mô tả sau nội suy, không phải phép kiểm tra chính xác gate trên quarter grid. Tín hiệu này hướng việc kiểm tra vào khả năng biểu diễn chi tiết và phạm vi hỗ trợ của supplier trước khi mở rộng calibration.

`fabric` cũng có nhiều vùng nhỏ nhưng AU-PRO0,7816 và phần tăng điểm phủ hầu hết vùng. Vì vậy kích thước nhỏ riêng lẻ không giải thích được thất bại. `fruit_jelly` có56/228 vùng không nhận tăng: cơ chế hạn chế hỗ trợ không chỉ riêng `can`. Cần đối chứng theo nhóm và regular/shift, không chọn expert theo tên nhóm.

## Ba giả thuyết có thể kiểm tra

1. **Chi tiết bị mất ở feature hoặc sampling.** Đo thay đổi feature với các perturbation cục bộ kích thước2/4/8/16/32 pixel, nhiều vị trí và mức tương phản, chỉ trên normals ngoài fit. Đo đồng thời false response do thay ánh sáng và độ ổn định của cùng vùng qua crop. Dùng đúng native7B và các layer đang có; không suy từ backbone nhỏ hơn. Nếu feature không có response đáng tin, đổi tail hoặc tăng decoder capacity khó giải quyết nguyên nhân này.

   Sau probe mới đăng ký đối chứng global, bốn ROI1x và cùng bốn ROI2x. ROI phải lấy từ quy tắc đã khóa trên normals/synthetic, có coverage ngoài đỉnh hiện tại; không dùng GT chọn vị trí. Cùng số ROI và context giúp tách tăng sampling khỏi thêm compute hoặc đổi crop. Crop normals cần calibration riêng trước public. [HiFRA-AD](https://www.mdpi.com/2073-8994/18/11/1922) cung cấp cơ sở cho sparse refinement và xử lý crop score shift; số AD2 của bài dùng TESTpriv/AU-PRO@0,30, không so trực tiếp với kết quả0,05 và hai split ở đây.

2. **Target quá sâu hoặc decoder có shortcut.** Probe sensitivity và effective rank theo layer trên cùng normals/synthetic; sau đó mới cố định cặp source→target. So reconstruction hiện tại với directed prediction ở cùng số tham số, steps, sampler và gradient mining. Giữ paired initialization, normal-only checkpoint selection, và đo loss/gradient parity trước training. [Fault-Guided Cross-Layer Prediction](https://arxiv.org/html/2611.08140v1) đề xuất vai trò layer từ cosine fault và sensitivity; bằng chứng chính ở DINOv2/AD/VisA/Real-IAD chưa xác nhận native7B/AD2 của dự án. Không bê nguyên chỉ số layer sang teacher khác.

3. **Local subspace bị positional variance chi phối.** Chỉ mở lại R27 sau khi semantic-free probes trên đúng teacher cho thấy một positional subspace ổn định ngoài fit. Đối chứng global PCA, local PCA và debiased local PCA phải giữ cùng estimator, data, rank/chi phí và normalization; thêm debiased global để tách hiệu ứng projection khỏi locality. [DPLM-AD](https://arxiv.org/html/2611.35541v1) là cơ sở cho cơ chế này. Rank32 và kết quả few-shot của bài không tự chuyển sang7B,64 normals hoặc AU-PRO0,05. Nếu debias làm mất response synthetic, dừng trước public.

## Điều kiện mở vòng tiếp theo

Trước hết hoàn tất và bàn giao bản nộp sum10 hiện tại cùng checksum. Không dùng điểm server private để chọn lại cấu hình của bản này. Lượt nghiên cứu mới cần profile normal-only rồi đăng ký riêng timeout, nguồn artifact, toàn bộ slot và phần chi phí còn lại theo từng tài khoản; giữ trần30 USD cùng dự phòng2 USD.

Probe không có quyền cấp private eligibility. Một candidate mới cần normal numerical/calibration gates, replay đối chứng, đánh giá đủ8 nhóm và regular/shift, macro/worst-category safeguards, paired seed confirmation và native float16/mask checks trước một lượt full khác. Đăng ký con số gate trước khi chấm candidate; không suy gate từ bảng chẩn đoán này. Public vẫn là development đã dùng lại, kể cả khi chưa xem một ablation cụ thể.

Những đường đã fail vẫn đóng: exposure/flat-field normalization, làm rỗng mask theo image threshold, attenuation highlight, đổi normalization để che regression, local PCA trực tiếp, và tăng độ phân giải đồng loạt. Một cơ chế mới phải có đối chứng phân biệt được nó với các thất bại này.

Cập nhật 08/12/2026: bản nộp sum10 đã hoàn tất full inference, checker chính thức và kiểm tra local toàn bộ archive. Xem [bản bàn giao](../reports/50-full-native-submission.md). Ba hướng phía trên là kế hoạch nghiên cứu tiếp theo, chưa thay đổi công thức đã khóa của bản nộp này.
