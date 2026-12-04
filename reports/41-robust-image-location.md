# Ước lượng bias residual theo từng ảnh

Đăng ký ngày04/12/2026 (Asia/Saigon) trong khi R37 đang chạy public, trước khi đọc quality. Đã biết normal metal R37 qua gate và variance kênh không đồng nhất; chưa biết kết quả anomaly. Đây là thiết kế tiếp theo có điều kiện, không thay primary R37 đang chạy.

[Protocol](../configs/experiments/modal/round12-robust-location-v1.json), cap mới3,30 USD. Chỉ chạy sau R37 đủ normal/numerical/control replay và public screen, app/receipt đã đóng; điều kiện quality R37 fail, hoặc nếu R37 pass thì actual-F7 R38 fail. Không tạo slot nếu không đủ điều kiện. SDK gross mới+cap+reserve2≤25.

## Cơ chế khác với đổi weight hoặc tăng decoder

Normal covariance cố định không bảo đảm khử được bias mới do ánh sáng của từng ảnh. Giả thuyết của dự án: phần biến đổi common-mode trong residual có thể được ước lượng robust từ phần lớn ảnh bình thường, trong khi lỗi nhỏ chỉ chiếm ít vùng.

Giữ nguyên alpha/variance từ48 normal của R37, teacher/weights R33. Chia grid chữ nhật thành8×8 cells không overlap theo integer boundaries; lấy mean residual từng cell rồi lower median của64 means theo kênh. Thay mean normal cố định bằng location của ảnh hiện tại. Không dùng GT, không chọn ROI theo điểm lỗi, không fit hệ số riêng theo ảnh test. P95 candidate lấy từ validation normal như cũ, sigma4/native/quarter không đổi.

Đối chứng R37 residual_z phải replay normal RMS≤1e−5/P95≤1e−6, public all/regular/shift≤1e−10 trước chấm GT candidate. Normal selected/audit mean candidate không quá3×fit-normal mean. Primary so R37 residual_z macro+0,01/worst≥−0,01; so cosine R33 cũng+0,01/worst≥−0,01; so balanced PCA mean macro≥0/worst≥−0,02; regular/shift macro không giảm ở mọi gate.

## Giới hạn đã biết trước

Unit fixture kiểm chứng phép trừ triệt tiêu channel-offset cộng đều ở **residual feature**, giữ một lỗi khu trú dưới nửa số cells, và cũng cho thấy fault cộng đều toàn ảnh sẽ bị triệt tiêu. Đây là hạn chế phân biệt nuisance/global fault, không được che bằng macro gain trên hai category. Ánh sáng RGB không nhất thiết là channel-offset; hiệu quả phải đo thực tế. Cell median không bảo đảm giữ lỗi trải rộng qua nhiều cells và chưa giải quyết ClassF1 hay mask calibration.

Đây là suy luận mới của dự án từ điểm yếu R36 và mô hình residual, không gọi là tái lập một bài báo. Chưa mở GPU/reservation ở thời điểm đăng ký; primary, số cell và mọi guard đã khóa trước khi chạy.

## Lỗi thư viện ở lượt đầu và recovery có giữ nguyên thuật toán

Lượt đầu dừng ở GPU fixture trước khi mở RGB fit/public: PyTorch không hỗ trợ `median(dim)` kèm indices khi deterministic mode bật. Hai normal worker có failed receipt; không coi đây là quality failure của phương án. Mã worker và helper đã launch được giữ nguyên, app đóng và mọi slot chưa chạy vẫn nằm trong ledger.

[Execution recovery](../configs/experiments/modal/round12-robust-location-stable-v1.json) dùng một study/envelope mới, cap3,30 USD: stable sort64 cell means rồi lấy phần tử `(N−1)//2`, đúng cùng lower-median statistic. Không đổi grid8×8, alpha, variance, normal/public gate hoặc tắt deterministic. Source mới phải qua GPU so NumPy trước ảnh normal. Giữ failed cost và reservation cũ, không retry slot cũ hoặc nâng chất lượng bằng một ngoại lệ tolerance.
