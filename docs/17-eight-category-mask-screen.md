# Mở rộng mask đã khóa lên tám category

Đăng ký ngày **03/12/2026**, Asia/Saigon, trước khi đọc metric mask mới trên can, fabric, rice và
wallplugs. Đây là screen phát triển, nối tiếp [pilot R1/R2](../reports/18-modal-reference-and-residual-pilot.md).
Public data của dự án đã được dùng trước đó; phép mở rộng này không phải xác nhận độc lập.

Giữ nguyên bank công bố, backbone/checkpoint, float32, tiling, threshold và morphology của
SuperADD. Không chọn expert theo category. Đối chứng và ứng viên dùng cùng continuous map M02
được sao chép và kiểm SHA; chỉ thay mask. Tái sử dụng kết quả bốn category đầu, không fit lại
baseline. Gate tái lập lịch sử ở rice vẫn **failed**; đây là so sánh với đầu ra M02 hiện tại,
không phải tuyên bố tái lập v6 lịch sử.

Protocol máy đọc: [released-superadd-full-mask-screen-v1.json](../configs/experiments/modal/released-superadd-full-mask-screen-v1.json).

Điều kiện sàng lọc phải đạt đồng thời:

- Macro SegF1 tăng ít nhất 0.01; không category nào giảm quá 0.05.
- Macro ClassF1 không giảm; không category nào giảm quá 0.03.
- Tổng ảnh normal báo nhầm không tăng; không category nào tăng FPR quá 0.05.
- Macro SegF1 riêng regular và shift không giảm.
- Các file continuous map trùng byte; AU-PRO không đổi.
- Cận dưới CI 95% của chênh lệch macro SegF1 lớn hơn 0.

CI dùng 10.000 bootstrap paired theo vật thể, seed 20261203. Category và nhãn good/bad xác
định strata; mọi capture cùng ID số của vật thể đi cùng nhau. Chỉ có một policy đã khóa.
CI theo category là mô tả; không chọn lại policy bằng CI hay metric public. Không nộp server
và không promote recipe trong screen này.

Trần mới **8 USD** ở workspace 1: bốn lane 1.8 USD/category và 0.8 USD chung cho chuẩn bị,
parity và thống kê. Cộng các trần R1 trước đó là 15.1 USD, dưới phân bổ round2 16 USD cho
workspace 1. Kiểm billing trực tiếp trước launch và giữ giới hạn chính 25 USD/workspace.
GPU A10 tối đa hai container song song. Lane riêng tránh ghi đồng thời cùng ledger; reserve
mỗi lần worker vào lại, gồm preemption. Checkpoint từng ảnh ở GPU, từng category ở CPU;
mọi lần tái sử dụng đều kiểm hash và input identity. Không tải data private.

Giá SDK lúc chuẩn bị: A10 + 4 core + 32 GiB **1.5452 USD/giờ**; CPU 4 core + 16 GiB
**0.3172 USD/giờ**. Reservation không phải hóa đơn; chi phí khởi động, lưu trữ, egress và phần
bị ngắt được phân biệt với ước tính theo thời gian công việc hoàn tất.
