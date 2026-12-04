# Kiểm tra mean PCA trong F7

Đăng ký ngày 04/12/2026 (Asia/Saigon), sau khi biết R34/R35. R35 cải thiện thành phần PCA ở cả hai nhóm; chưa biết khi ghép vào F7 thì các vùng tăng điểm có còn tác dụng. Một candidate duy nhất giữ nguyên B và policy boost hiện tại, thay supplier PCA bằng mean đã khóa. Đây là phép thử thăm dò trên hai nhóm development đã dùng nhiều lần.

[Protocol](../configs/experiments/modal/round10-balanced-fusion-v1.json): `B+0.1*clip(mean-1,0,3)*(B>=1)`. Gate macro AU-PRO@0,05 tăng ít nhất 0,01; worst-category ≥−0,01; macro regular/shift không giảm. Không quét weight hay chọn policy riêng theo category. Chỉ đọc candidate mean sau khi replay F7 cũ so R29 H100 all/regular/shift sai lệch ≤1e−10. Replay giữ thứ tự R20, native size, label, GT SHA và dtype; không nới tolerance khi lệch.

Export B-only từ account1 có cap mới 0,10 USD; SHA/marker của cache R20 và readback từng array phải đúng. Các NPZ và sidecar chỉ chuyển qua thư mục artifacts bị ignore sang private volume account3, không có RGB, GT hoặc credential. CPU fusion account3 cap mới 0,25 USD, không GPU; từng account phải thỏa SDK gross mới+cap+reserve2≤25 USD. Worker không retry, reservation trước launch, giữ receipt và dừng app sau hoàn tất. Không đổi production, không chấm mask/F1 hay nộp private.

## Chẩn đoán sau khi biết R36 không đạt

R36 hoàn tất, macro0,703441→0,708198, chưa đạt delta0,01; metal+0,014980, wall−0,005466. Trước khi đọc GT attribution mới, đăng ký [chẩn đoán score change](../configs/experiments/modal/round10-boost-diagnostic-v1.json), cap riêng0,15 USD. Chỉ đọc hai map control/candidate đã đóng băng và GT, đưa về native rồi tách change mass/diện tích tăng giảm trên GT/background, normal/anomalous, regular/shift. Không tạo dự đoán, ngưỡng hoặc candidate mới. Chênh meanΔGT−meanΔBG chỉ là diagnostic tương phản trung bình, không phải chứng minh nhân quả hoặc thay thế AU-PRO theo region.

## Kết quả F7 và quyết định

**R36 FAIL quality gate**, thực thi hoàn tất. Sáu metric F7 lịch sử all/regular/shift của hai nhóm replay sai lệch0, trước khi mở candidate mean. Cả264 ảnh được chấm trên cùng record order R20, native geometry và GT SHA. Tỷ lệ trộn/boost không thay sau khi đọc kết quả.

| AU-PRO@0,05 | F7 cũ | F7 mean PCA | Chênh lệch |
|---|---:|---:|---:|
| sheet_metal, all | 0,688594 | 0,703574 | +0,014980 |
| wallplugs, all | 0,718288 | 0,712822 | −0,005466 |
| Macro all | 0,703441 | 0,708198 | +0,004757 |
| Macro regular | 0,739178 | 0,748113 | +0,008935 |
| Macro shift | 0,702663 | 0,707114 | +0,004450 |

Worst-category và regular/shift macro safeguards qua, nhưng macro gain không đạt0,01. Wall regular tăng0,783154→0,785088, shift giảm0,718535→0,712601. Component mean ở wall tăng0,682830→0,707135 nhưng khi ghép F7 lại giảm: đây là tương tác giữa các supplier và policy ghép, không chỉ là cùng một gain bị giảm biên độ. Không nâng production hoặc chọn mean riêng cho metal.

![Component gain và tác dụng trong F7](figures/round10-balanced-fusion.png)

## Hạn chế của policy ghép đang đo được

Policy chỉ cho PCA thay đổi score tại quarter pixels có B≥1, tương ứng11,86% diện tích metal và21,37% wall. Score thực sự đổi ở5,53%/10,17% quarter pixels; mean absolute boost change trung bình toàn ảnh0,001200/0,001335. Vì vậy một thay đổi đáng kể ở standalone PCA chỉ tác động lên một phần score F7. Đây là quarter-map support, không phải native GT coverage.

Ở wall, vùng có boost tăng từ7,51% lên10,26% quarter pixels; điểm tăng tại7,22% và giảm tại2,96%. Metal có điểm tăng1,38%, giảm4,15%. Những đếm này chưa có GT nên không được gọi phần tăng là FP hay phần giảm là bỏ sót. GT attribution native bên dưới được đăng ký riêng sau kết quả, để kiểm tra chính xác hơn tương tác này.

Mean P95 được tính từ validation normal, metal0,9872497024/wall0,9880750244; không fit trên public. B được giữ nguyên dtype/array bytes và transfer SHA, public RGB/teacher không chạy lại. Không có chấm mask hoặc SegF1/ClassF1 mới; không suy ra mask native bất biến từ support quarter map.

## Native GT attribution đã hoàn tất

Hai CPU worker đọc lại frozen control/candidate, cùng nội suy native như scorer; GT SHA và geometry được kiểm. Không có prediction hoặc threshold mới. Đơn vị bên dưới là **chênh score thô**, không phải AU-PRO/FPR.

| Nhóm | MeanΔ nền, normal shift | MeanΔ nền, ảnh lỗi shift | MeanΔ GT, ảnh lỗi shift |
|---|---:|---:|---:|
| sheet_metal | −0,000239 | −0,001130 | −0,018574 |
| wallplugs | +0,000561 | +0,000630 | −0,005162 |

Wall shift có10,35% native pixels normal tăng điểm; trên ảnh lỗi shift,10,40% background tăng điểm so3,77% giảm. GT shift có5,36% pixels tăng và18,61% giảm. Hướng tăng background/giảm GT phù hợp với hồi quy wall shift đã đo, cho thấy thay supplier có tác dụng bất lợi trong policy ghép hiện tại.

**Giới hạn quan trọng:** metal cũng giảm mean score GT nhiều hơn mean background nhưng AU-PRO vẫn tăng. Do đó không thể lấy meanΔGT−meanΔBG làm surrogate của AU-PRO, suy ra toàn bộ nguyên nhân hoặc chọn model/weight bằng bảng này. AU-PRO đo đường cong thứ hạng và trung bình theo region; thống kê mean pixel không giữ các thông tin đó. Diagnostic mới không đảo kết luận gate và không dùng để chọn candidate riêng theo category.

[Kết quả native đầy đủ](studies/modal/round10-boost-diagnostic/result.json), [summary và kiểm chứng](studies/modal/round10-summary.json).

## Chi phí và kiểm chứng cuối

| Công đoạn | Cap USD | Reservation USD | Worker active estimate USD |
|---|---:|---:|---:|
| B-only export, account1 | 0,10 | 0,060549 | 0,010874 |
| F7 replay + candidate, account3 | 0,25 | 0,189081 | 0,036505 |
| Native attribution, account3 | 0,15 | 0,121015 | 0,013795 |

Tổng worker active khoảng**0,061174 USD** cho lượt này; cộng R34/R35 khoảng**1,917452 USD**. Estimate không gồm controller/build/startup/storage/egress, không phải hóa đơn. SDK gross account1 tại closeout22,34427853 USD; account3 sau diagnostic15,27129405 USD, còn giữ reserve2 dưới main cap25. Không lấy hiệu snapshot làm phí riêng vì meter có thể lag/revise.

Export/F7/diagnostic đều completed; không có lỗi runtime hoặc started reservation thiếu receipt. App được xác minh trực tiếp theo owned ID là stopped, visible active MVI tasks0. Lịch sử export đã ra khỏi recent-app list nên giữ thêm lifecycle proof, không gán task count giả cho row vắng mặt. [Account1](studies/modal/round10-account1-closeout.json), [F7 account3](studies/modal/round10-account3-closeout.json), [diagnostic closeout](studies/modal/round10-boost-diagnostic/closeout.json).

Transfer prepare và cloud worker đã kiểm264 B arrays với dtype/shape/bytes/SHA. Report validator kiểm5/32/33 source SHA còn khớp, metadata provenance của transfer,6 metric control replay lỗi0, quyết định gate tái tính, geometry GT/background khớp R34, native change count/sum nhất quán và production diff từ6108496 rỗng. Reference JSON đã upload được Git giữ nguyên bytes kể cả CRLF để SHA không đổi khi checkout. NPZ/data/weights vẫn private và ignored; chưa nộp private/push hoặc xác nhận rank.

## Hướng kỹ thuật tiếp theo

Kết quả hiện tại không ủng hộ tăng boost hoặc chọn weight theo hai nhóm này. Ưu tiên ablation **scoring trên cùng decoder đã đóng băng**: cosine hiện tại so một residual L2 chuẩn hóa bằng normal, giữ nguyên feature/weights/role; dùng PCA group và mean làm đối chứng mạnh. Phép này kiểm tín hiệu độ lớn mà cosine loại bỏ, đồng thời đo nguy cơ tăng nhạy với ánh sáng. Đây là đề xuất chưa đăng ký cap/chưa chạy, cần normal gate và replay trước public.

Cần xử lý đúng độ lớn prediction trước phép thử đó: loss cũ là cosine nên không ràng buộc biên độ output. Không dùng L2 thô giữa teacher và prediction, hoặc L2 giữa hai unit vector (khi đó L2²=2×cosine-distance, không tạo scoring rule mới). Một candidate khả thi là fit một scalar dương cố định mỗi group từ48 fit-normal: `alpha=sum(f*p)/sum(p*p)`, rồi chấm `||f-alpha*p||²`; scale bản đồ tiếp tục lấy từ validation normal riêng. Alpha không được fit lại theo từng ảnh test; nếu normal holdout không ổn định thì dừng trước public. Đây là thiết kế của dự án để kiểm giả thuyết, chưa có bằng chứng accuracy.

Chỉ sau đó mới kiểm capacity pointwise256→width lớn hơn bằng cùng loss/scoring và lịch train, sử dụng cache normal/early-stop đã qua parity để giảm chi phí. Spectrum rank không chứng minh tăng width có lợi và không thay phép so matched. Cache đầy đủ cần đo RSS thực tế, budget storage/transfer và parity theo toàn bộ original trước huấn luyện; probe một ảnh chưa đủ để coi tối ưu đã hoàn thiện.

Một hướng fusion mới phải kiểm cả calibration giữa B/PCA và quyền thay đổi score ngoài B≥1; không chỉ đổi hệ số cộng. Chỉ mở một policy toàn cục đã khóa từ normal/synthetic holdout, so F7 replay thật, rồi xác nhận trên nhóm chưa dùng. Các đề xuất này không là bằng chứng thắng v6/private/top100 và không được cấp reservation tự động từ lượt đã đóng.
