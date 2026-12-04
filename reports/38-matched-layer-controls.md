# Đối chứng cùng feature, dữ liệu và chẩn đoán hồi quy

Đăng ký ngày04/12/2026, Asia/Saigon, tiếp theo R33. User yêu cầu phân tích nguyên nhân và kiểm chứng giải pháp. Hai nhóm development cũ sheet_metal/wallplugs, một seed; không phải xác nhận độc lập/private rank.

## Các câu hỏi chưa được cô lập

R33 pointwise tăng metal0,633851→0,783667 nhưng giảm wall0,682830→0,654032. Attention giảm thêm ở cả hai nhóm. Chưa đủ cơ sở quy gain metal cho decoder vì representation9/17/25/33, số ảnh48 thay64, smoothing và scoring cùng khác PCA anchor.

[Protocol R34](../configs/experiments/modal/round9-layer-controls-v1.json) khóa năm nhánh PCA: anchor64/sigma0, cùng anchor/sigma4/thang cũ, anchor/sigma4/hiệu chuẩn lại, last38/39-PCA48/sigma4 và group9/17+25/33-PCA48/sigma4. Hai PCA48 dùng đúng48 R33 fit originals, EV0,99/F64 và cùng policy calibration. Các chênh lệch tuần tự kiểm smoothing, calibration, số ảnh và feature supplier; so group-PCA với pointwise vẫn là quality comparison giữa hai scoring rule khác nhau.

Primary group48−late48 macro≥0,01, worst≥−0,02, regular/shift không giảm; đồng thời group48−anchor macro≥0,015, worst≥−0,02, regular/shift không giảm. Các control khác dùng giải thích, không chọn winner/category sau public.

## Replay và chẩn đoán nguyên nhân

Trước GPU mới, CPU phải replay chính xác R33 pointwise/contextual/PCA all/regular/shift≤1e−10 từ maps đã khóa, SHA/GT/ID/order được kiểm. Fixed normalized score≥1 được dùng riêng để đếm TP/FP/FN, tách normal/anomalous và regular/shift. FP trên ảnh lỗi chia khoảng cách GT≤4/≤16/≤64/>64 native pixels. Đây là GT-privileged diagnostic, không là morphology mới, server SegF1/ClassF1, population FPR hoặc ngưỡng được chọn lại. Nhánh blur chưa hiệu chuẩn cố ý giữ thang cũ.

Bổ sung mô tả sau khi đọc R34a: tính diện tích background theo cùng distance bands từ GT, để chuẩn hóa FP bằng exposure. Phần lớn FP ở xa có thể phản ánh phần lớn background vốn ở xa; chỉ phần trăm FP thô chưa đủ để kết luận model ưu tiên sai vùng xa. Addendum này không thay model, metric, threshold hoặc primary gate; được ghi riêng là phân tích hậu nghiệm.

Smoketest normal kiểm PCA probe cũ và tính số F64. Hai probe tối ưu riêng kiểm early-stop tại33 và cache F32 host bằng group/loss/gradient/one-update parity rồi đo thời gian; temporary weights bị bỏ. Các tối ưu chưa được bật trong main PCA path, nên không dùng một profile pass để thay numerical supplier giữa lượt.

## Tài nguyên và điều kiện mở public

Account3, tổng cap5,40 USD chia hai sub-envelope: R34a CPU replay/diagnosis0,25 USD và R34b PCA5,15 USD. R34a phải hoàn tất, stopped/0 task và kiểm SHA receipt trước khi R34b mở GPU; không tái dùng reservation. SDK gross mới+cap+reserve2≤25 USD. Preflight120s, replayCPU900s/category trước GPU, smokeGPU300s, fit+normalGPU600s/category, publicGPU900s/category, scoreCPU900s/category; tối đa hai worker mỗi category-stage, không retry. Toàn bộ slot giữ ledger trước từng substage; study cũ đã đóng.

Sau fit numerical/normal gates ở cả hai nhóm mới mở public. PCA anchor normal scale phải replay≤1e−6, public metric≤1e−10, hai normal maps/group phải replay≤1e−5. Chưa có fusion, mask export, production hoặc private upload. Rice M02 gate lịch sử vẫn FAIL.

## Phép kết hợp có điều kiện đã đăng ký trước khi đọc quality R34

Từ giả thuyết representation bổ sung nhau, đăng ký riêng [R35 fixed mean](../configs/experiments/modal/round9-fixed-mean-v1.json), cap mới0,25 USD. Chỉ kích hoạt sau R34b completed quality screen nhưng fail một gate, app stopped và receipts kiểm xong. Candidate duy nhất là `0,5×late48_s4+0,5×group48_s4`, rồi chuẩn hóa bằng validation normal P95, cùng trọng số trên mọi category. Không quét weight, chọn category hoặc dùng GT để hiệu chuẩn.

R35 dùng cache SHA, không GPU/prediction RGB mới; kiểm replay matched controls và anchor trước khi chấp nhận score. Gate so late48 và so anchor giống các mức đã khóa trong protocol; không biến failure R34 thành pass. Đây là thử nghiệm kết hợp thăm dò sau R33 và normal spectrum, không phải xác nhận độc lập. Nếu R34 đã qua mọi gate thì không mở R35 này.
