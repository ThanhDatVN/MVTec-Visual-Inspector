# Kiểm chứng local PCA trên native 7B

Đăng ký ngày04/12/2026, Asia/Saigon. Sau khi phép trừ CLS của R25 thất bại, R27 kiểm tra giả thuyết normal có nhiều kiểu bề mặt: mỗi kiểu dùng một PCA riêng, score lỗi là residual tới tổ hợp subspace phù hợp nhất. Đây là phép thử development trên hai nhóm pilot cũ, chưa xác nhận thứ hạng private.

## Cấu hình đã khóa

- `sheet_metal` và `wallplugs`, cùng64 normal gốc của R20/R25, seed0, checkpoint7B cũ, block38/39, native grid chữ nhật, exact H100 và F64 PCA99%.
- K=4 cố định; lấy256 patch/ảnh để fit centroid ở block38, farthest-first seed0 rồi25 vòng Euclidean Lloyd. Lượt thứ hai phân toàn bộ patch normal, tích lũy Chan moments riêng cho từng layer/cụm. Mỗi cụm cần≥4097 patch và≥8 ảnh gốc đóng góp.
- Hai layer dùng cùng assignment khi fit và cùng component khi query. Sau chuẩn hóa residual từng layer, lấy mean theo layer trong mỗi component rồi min theo component. Các P95 và ngưỡng mask chỉ lấy từ validation normal.
- Đối chứng giữ nguyên PCA/normalization/map H100 của R25. Encoder chạy lại phải phát lại global maps với relative RMS≤1e−5; B và tổ hợp global phải phát lại AU-PRO tới1e−10, cùng số đếm mask gốc.
- Giữ bonus R20 `B + .1*clip(PCA-1,0,3)*(B>=1)` và morphology cũ. Không chọn K, category weight hoặc cutoff theo điểm public.

Primary: macro AU-PRO tăng≥0,015, worst category≥−0,02, regular/shift không giảm. Chỉ đủ điều kiện thử mở rộng nếu SegF1/ClassF1 cũng không giảm và FPR ảnh normal không tăng. Paired bootstrap10.000 lần theo vật thể gốc, giữ các capture cùng nhau, seed20261204. Không chọn seed hoặc checkpoint bằng nhãn public.

## Nguồn kỹ thuật và giới hạn

[LocalSubspaceAD](https://arxiv.org/html/2611.32424v1) dùng k-means/PCA riêng và min residual. Biến thể DINOv3 của bài giữ cùng component qua các layer. Bản R27 của dự án dùng7B, K4, không xoay ảnh và chuẩn hóa P95 như đối chứng; không tái lập cấu hình K128/backbone/pooled-noise normalization của bài. Kết quả CNN local PCA R8 đã âm tính; chưa có bằng chứng cho cấu hình7B mới trước phép thử này.

Smoke chỉ dùng normal để kiểm H100/backend, native geometry, bản đồ global, K1 so với4 subspace trùng nhau, fixture4 cụm tách biệt và chi phí head. Sau smoke, cả hai nhóm phải qua fit/coverage/numerical/calibration gates trước public.

## Ngân sách và trạng thái

Trần **5 USD, account1**. Trước launch cần gross hiện tại +5 USD cap +1 USD dự phòng không vượt trần chính25 USD. Worker giữ slot trước mọi cuộc gọi; timeout300s smoke,600s/nhóm fit+calibration,600s/nhóm query,600s/nhóm CPU metric. Không retry slot đã bắt đầu; reservation thiếu receipt vẫn giữ lại để kiểm tra.

Đăng ký nguồn/cấu hình và10 kiểm thử local trước launch trong commit `15eb4bd`; R28 đăng ký riêng trong `b5a019a`. Production, baseline, recipe và lần nộp private giữ nguyên; rice M02 gate vẫn FAIL.

Smoke qua trên exact H10080GB, cùng backend identity R25; sai số global-map bằng0 ở hai layer của cả hai frame normal. Native grids66×264 và128×153 được giữ nguyên. Forward chẩn đoán1,630/1,555s; tổng head K1+K4 trùng subspace0,079/0,114s. Đây là chi phí trên một frame/category, không phải latency thực tế của model local đã fit hoặc dự toán full workflow. Peak smoke14,592GiB.

Fit/normal cũng qua: mỗi cụm của cả hai nhóm có đóng góp từ64/64 ảnh gốc. Số patch/cụm ở sheet_metal là245.722/185.810/188.631/494.973; wallplugs292.189/765.544/150.297/45.346. Cả16 PCA fit qua orthogonality/probe/energy gates. Sai số phát lại global-map ở toàn bộ52 normal validation bằng0. Normal worker288,88/365,31s, peak15,619/15,891GiB. Các gate này kiểm số học/coverage/calibration hữu hạn, không chứng minh robustness hoặc kiểm soát FPR ngoài domain normal.

## Kết quả local PCA

Đã chấm đủ264 ảnh public. Global map phát lại sai số0 ở cả264 ảnh; AU-PRO B và tổ hợp global cũng như toàn bộ mask counts phát lại chính xác. Cùng backend identity qua smoke/fit/calibration/query.

| AU-PRO@0,05 của tổ hợp | Global PCA H100 | Joint local K4 | Chênh lệch |
|---|---:|---:|---:|
| sheet_metal | 0,688594 | 0,692428 | +0,003833 |
| wallplugs | 0,718288 | 0,690703 | −0,027585 |
| Macro | 0,703441 | 0,691565 | −0,011876 |
| Macro regular | 0,739178 | 0,735680 | −0,003498 |
| Macro shift | 0,702663 | 0,691039 | −0,011624 |

SegF1 macro giảm **0,299824→0,258060**; CI95% paired object-bootstrap cho chênh lệch **[−0,066484; −0,006424]**. ClassF1 cùng0,816176 và normal-image FPR cùng1,0. Wallplugs có FP pixels7.140.639→13.599.832, trong khi TP990.417→1.001.752. Suy giảm AU-PRO cho thấy vấn đề cũng có ở thứ tự score, không chỉ ngưỡng mask. Chưa cô lập được nguyên nhân cơ chế; coverage/rank normal không dự đoán được quality.

Primary gate và next-stage gate **FAIL**: macro, worst category và regular/shift đều không đạt. Dừng cấu hình K4 đã đăng ký; không ghép riêng nhóm có gain hoặc đổi K/ngưỡng theo kết quả này. Không suy rằng mọi local subspace đều thất bại; đây chỉ là kiểm chứng cấu hình native7B/K4/P95 đã khóa, khác paper reproduction. Giữ PCA global làm nguồn7B.

[Kết quả R27](studies/modal/round5-local/result.json), [smoke](studies/modal/round5-local/smoke.json), [receipt cuối](studies/modal/round5-local/final-billing-and-apps.json).

## Gói đầu ra tách map và mask R28

Đăng ký riêng một lượt CPU cap0,40 USD, không GPU, trên8 nhóm R20. Map lấy đúng mảng `bounded` đã chấm; mask lấy nguồn `control B`, ngưỡng và morphology cũ. Worker tạo mask PNG native, đọc lại, tính lại pixel/image counts trên từng ảnh và yêu cầu phát lại chính xác kết quả B. Đối chiếu SHA/ID/capture/GT cho1.084 ảnh; map liên tục giữ nguyên và AU-PRO được kế thừa, không gọi đây là chấm scorer mới.

Đây là khắc phục regression mask của tổ hợp7B bằng cơ chế tách hai file đầu ra mà dự án đã dùng ở v6; không phải kiến trúc mới. Điểm tổng hợp của hai nguồn đã biết trước. Việc chạy chỉ xác minh gói ghép đúng và tạo artifact cụ thể, không phải xác nhận độc lập. Báo toàn bộ8 nhóm, không chọn mask supplier theo category. Paired bootstrap giữ các capture cùng vật thể, so với mask `bounded` cũ.

Tổng cap mới R27+R28 là5,40 USD, thêm1 USD dự phòng trên gross lúc bắt đầu R27; envelope phải≤25 USD. Hai job dùng ledger/attempt riêng và giữ reservation thiếu receipt. Gói chỉ chứa dự đoán public; không tạo hoặc gửi submission private.

Nhánh quyết định ảnh riêng trong kế hoạch tương lai phải chuyển quyết định thành mask rỗng/mark theo format server rồi kiểm chứng cả SegF1 và ClassF1. Không xuất một nhãn ảnh độc lập rồi coi nó thay thế được ClassF1 server. E14 đã thử top0,1/1/5% score và không sửa được các nhóm yếu; không lặp lại phép quét đó trong lượt này.

## Kết quả gói map và mask

R28 đã hoàn tất8 nhóm/1.084 ảnh. Mỗi mask PNG native được đọc lại và so pixel chính xác trước khi tính metric. Toàn bộ pixel/image counts B phát lại đúng ở all/regular/shift. SHA từng nguồn map khớp metadata R20 đã lưu; các số đếm đối chứng từng ảnh dùng bootstrap khớp result R26 đã pin. Không đọc thêm RGB hoặc chạy encoder.

| Macro trên8 nhóm | R20 map7B và mask riêng | R28 map7B và mask B |
|---|---:|---:|
| AU-PRO@0,05 | 0,639820 | 0,639820, kế thừa cùng map |
| SegF1 | 0,470773 | 0,520359 |
| ClassF1 | 0,794180 | 0,797775 |
| FPR ảnh normal | 1,000000 | 0,975000 |

Paired object-bootstrap CI95% chênh lệch SegF1 **[+0,007011; +0,127314]**, ClassF1 **[−0,001475; +0,009461]**. Đây là mô tả development cho hai nguồn đã biết; không phải bằng chứng độc lập hoặc cải thiện private. FPR97,5% vẫn rất cao. Gói ghép khắc phục regression mask của R20, chưa giải quyết được classifier.

Artifact public nằm ở results volume account1, thư mục `/round5-outputsplit/79bb1b04bde39ea25cd5`: mask PNG trong `masks/`, manifest từng category trong `evaluation.json`. Manifest tham chiếu NPZ map7B cũ, array `bounded`, cùng SHA và kích thước native. Khi dựng score native, giữ `postprocess_map(..., input_size=native, native_size=native, sigma=0)`. Đây chưa phải gói submission private hoặc thay đổi exporter production.

[Kết quả và manifest](studies/modal/round5-outputsplit/result.json), [receipt đóng app](studies/modal/round5-outputsplit/final-billing-and-apps.json). App stopped,0 task;3/3 source checks qua. Giữ0,238643 USD, worker active ước tính **0,013618 USD**, đủ8 attempt receipt, không có reservation worker thiếu receipt. Ước tính không gồm controller/startup/build/storage/egress và không phải hóa đơn.

## Kiểm chứng và đóng đợt

R27 đã stopped,0 task;11/11 source checks qua. Giữ4,112032 USD, worker active ước tính **1,934337 USD**, đủ7 attempt receipt. Cả hai study không có attempt lỗi hoặc reservation worker thiếu receipt. Tổng cap5,40 USD, held4,350675 USD và worker active **1,947956 USD**, chưa gồm controller/startup/build/storage/egress; không phải hóa đơn.

[Kiểm kê account1](studies/modal/round5-account-closeout/account1.json) ghi0 task MVI đang hoạt động, gross workspace20,475253 USD dưới trần25 USD. Meter này gồm công việc cũ, có thể cập nhật trễ hoặc điều chỉnh; không lấy chênh lệch meter để gọi là chi phí riêng của vòng5.

10 kiểm thử local và Ruff qua. Cloud smoke kiểm fixture4 cụm tách biệt, K1/4 subspace trùng nhau và bản đồ global;16 local PCA fit kiểm covariance/probe/energy. Metric replay và PNG readback kiểm trên dữ liệu thực. Production/recipe/baseline giữ nguyên. Helper đọc status được bổ sung retry khi controller đang ghi JSON; không đổi worker số học sau launch.

[Tóm tắt máy đọc](studies/modal/round5-summary.json), [receipt kiểm chứng](studies/modal/round5-validation.json), [script dựng biểu đồ](../scripts/report_round5.py).

![Local PCA và gói map mask tách nguồn](figures/round5-local-outputsplit.png)

## Quyết định phát triển tiếp

Giữ global PCA7B; giữ gói map7B/mask B như artifact nghiên cứu đã kiểm chứng để không lặp regression mask. FPR normal97,5% vẫn là điểm nghẽn. Không mở rộng local K4 hoặc chọn riêng sheet_metal sau khi thấy điểm.

Ưu tiên phép thử sửa **hướng residual ánh sáng** với retrieval/reference giữ cố định, từ normal photometric pairs và kiểm giữ nhạy với thay đổi cục bộ trước public. Đây là cơ chế khác ép feature invariant của R18; xem [thiết kế từ TRAC-AD](33-cls-and-component-evidence.md). Không dùng lại phép quét top-k, gain/gamma toàn ảnh hoặc ngưỡng public đã thất bại. Decoder foundation cũng cần protocol mới với full-frame normal ngoài fit của mọi supplier; chưa được chạy trong vòng này.

Không có private upload hoặc chứng cứ top100 từ các điểm trên. V6/LR2 lịch sử vẫn chưa được replay bằng cache thực; rice M02 gate giữ FAIL.
