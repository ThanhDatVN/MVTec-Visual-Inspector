# Thử nghiệm tiếp sau sum10

08/12/2026, Asia/Saigon. Theo yêu cầu tiếp tục nghiên cứu, giữ archive sum10 đã kiểm chứng làm bản nộp thử. Không dùng chất lượng hoặc điểm private để chọn phương pháp tiếp theo.

R61 kiểm tra giả thuyết gate cứng loại bỏ supplier có ích tại B<1. Hai đối chứng đăng ký trước là gate mềm clip(B,0,1) và bỏ gate; giữ nguyên supplier, seed0, hệ số0,1, clip PCA3/HM10, tail normal và mask. Đây là một family mới có hai phép thử trên public development đã dùng lại, không phải tập kiểm tra độc lập. Replay incumbent toàn bộ8 nhóm phải sai khác không quá1e-10 trước khi chấm hai candidate. Candidate cần tăng macro ít nhất0,003, không giảm category quá0,01, không giảm macro regular/shift và qua cả bốn đối chứng lịch sử. Sai khác F16/F32 tối đa0,003; mask giữ nguyên từng SHA và counts. Chọn một công thức toàn cục theo macro, tie ưu tiên soft; nếu không đạt giữ hard. Seed0 thắng vẫn phải xác nhận paired seeds1/2 trước full private. Config [R61](../configs/experiments/modal/round61-support-gates-v1.json), mã [đánh giá](../scripts/research_support_gates.py).

R60 tiếp tục kế hoạch normal/synthetic trong docs25: đo sensitivity theo layer, kích thước perturbation và ROI, cùng positional subspace trên đúng native7B. Kết quả probe chỉ quyết định cơ chế nào đáng thử tiếp, không cấp quyền private eligibility. Profile, số lượt forward, nguồn normal, timeout và envelope toàn bộ đường tới archive mới phải được khóa trước khi chạy Modal.

Mỗi tài khoản giữ trần tích lũy30 USD và dự phòng2 USD. R61 dùng CPU local. Không sửa worker đã khóa SHA của các nghiên cứu cũ; không đổi production.
