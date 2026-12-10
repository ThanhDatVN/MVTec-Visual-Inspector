# Diễn giải kết quả server và công việc sau lượt ungated

08/12/2026, Asia/Saigon. Đây là kế hoạch **sau khi đã đọc feedback server**, chưa phải một protocol đã chạy hoặc bằng chứng xác nhận độc lập mới. [Báo cáo trực quan](../reports/61-ungated-server-results.md) và [receipt phân tích](../reports/studies/ad2-server/ungated-20261208/analysis.json) giữ số liệu và nguồn.

## Điều gì đã được xác nhận

| Câu hỏi | Bằng chứng hiện có | Giới hạn |
|---|---|---|
| Recipe hoàn chỉnh có hơn v6 về map liên tục không? | AU-PRO private 62,97 -> 71,47; mixed 60,73 -> 70,32 | So hai hệ thống hoàn chỉnh; không quy riêng gain cho support gate |
| Mask có tốt hơn đáng kể không? | SegF1 chỉ +0,03 / +0,02 điểm; ClassF1 -0,18 / +0,01 | Chưa có CI hoặc private breakdown; chưa chứng minh cải thiện F1 |
| Đã đạt top 100 chưa? | Snapshot 1.117 entry: AU-PRO private hạng so sánh196, mixed105; SegF1 mixed91, ClassF1 mixed94 | Hạng theo từng chỉ số, có ties; không phải bảng unique-team hoặc challenge |
| Đã biết runtime/memory chưa? | UI n/a; API dùng0 cho hai trường thiếu | Không được báo0 ms/0 MB, không dùng thời gian tải file làm runtime |

API công khai xác nhận đúng tên `LTD-GlobalSum10-Ungated-s0`, project URL và cả sáu điểm trong ảnh. Mọi phép tính dùng các số trung bình đã hiển thị. Không đọc `objScores` hoặc private GT để chọn hướng kỹ thuật.

## D0 - Chẩn đoán nhánh mask trên public trước khi chọn recipe

Giữ map/mask ungated làm đối chứng và kiểm replay SHA/counts trước phân tích. Tổng hợp FP/FN theo nhóm, kích thước lỗi, vùng ngoài vật thể và regular/shift; báo cả image FPR trên normal. Mọi khoảng tin cậy phải resample theo object đã ghép capture, không coi mỗi ảnh cùng vật thể là mẫu độc lập.

Mục tiêu là xác định lỗi còn lại đến từ bỏ sót lỗi nhỏ, false alarm xa vùng vật thể, sai biên hay quyết định image-level. Bảng trung bình server không phân biệt được các khả năng này. Chưa đủ bằng chứng để khóa một kiến trúc mask mới; không mở lại quét morphology hoặc published-mask fusion đã thất bại mà không có cơ chế và đối chứng mới.

Đầu ra cần có trước D1: bảng lỗi public đủ8 nhóm, đối chứng mask khớp chính xác, một giả thuyết cơ chế được hỗ trợ bằng dữ liệu, và phân biệt rõ phần phân tích có dùng GT với phần fit/calibration normal-only.

## D1 - Chỉ mở một family mask hữu hạn sau D0

Trước khi chấm candidate, ghi rõ công thức, supplier, normal roles, ngưỡng nào được fit, số candidate và tie-break. Tách thay mask khỏi thay map liên tục để biết thay đổi nào tạo gain.

Đề xuất tiêu chí để đăng ký sau D0: public macro SegF1 tăng ít nhất1,0 điểm; ClassF1 giảm không quá0,5 điểm; worst-category SegF1 không giảm quá1,0 điểm; regular/shift không giảm; normal image FPR không tăng. Nếu thay threshold global, phải xác định nó từ train/validation normal đã khóa, không quét theo private feedback. Các giá trị này là đề xuất chưa thực thi, không phải kết quả đã đạt.

Kiểm đủ8 nhóm và paired bootstrap trước khi quyết định. Nếu có stochastic fitting, mở hai paired seeds xác nhận theo protocol riêng. Không dùng category routing được chọn sau khi nhìn private scores.

## D2 - Đo end-to-end trước khi công bố hiệu suất

Helper early exit đã giữ nguyên feature ở8 normal và cải thiện warm feature extraction1,15x/1,98x cho hai tập layer. Chưa suy ra end-to-end latency của pipeline native retrieval + PCA + mining.

Khóa cùng hardware/software, input geometry, batch1 và danh sách ảnh; báo model load riêng với steady-state inference, decode/preprocess, scoring, postprocess và export. Dùng CUDA synchronization, peak VRAM và peak host RSS. So baseline với early exit trên cùng implementation; require feature, map, mask và metric parity trước khi đổi implementation. Dùng [code utils chính thức](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2) để thống nhất cách báo runtime/memory nếu điền lại trên web.

## D3 - Giữ ungated làm đối chứng map

Debias/rank/locality, directed linear/nonlinear và uniform/RGB diffusion đã có kết quả âm theo các gates đã đăng ký. Không quét thêm tham số của cùng family chỉ vì điểm server chưa đạt top100. Một hướng mới, chẳng hạn guidance bằng feature thay cho RGB, cần một protocol mới và bằng chứng normal/proxy riêng; R78 không chứng minh mọi feature-guided graph thất bại.

Nếu mở supplier mới, giữ nguyên full-eight, worst-category, regular/shift, seed và nativeF16 safeguards. Gain public của support-gate ablation là1,297768 điểm; gain server so v6 là8,50/9,59 điểm và có nhiều thay đổi đồng thời.

## Ngân sách và giới hạn đánh giá

Lượt soạn tài liệu không chạy Modal, không tạo archive hoặc nộp web mới. Trước bất kỳ compute trả phí tiếp theo, chụp lại meter cả account liên quan, giữ các reservation thất bại/egress/storage và trần30USD/account đã được người dùng cho phép. Không xóa các hold cũ để tạo room giả.

Giữ bản nộp ungated và provenance đã khóa làm mốc hiện tại. Private feedback đã được quan sát qua các bản v1/v6/ungated, vì vậy lượt sau không được mô tả là một holdout hoàn toàn chưa từng xem. Không tái dùng feedback server để quét threshold hoặc chọn family rồi gọi cùng feedback đó là xác nhận độc lập.
