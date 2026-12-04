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

Kết quả và biên nhận được bổ sung sau khi job hoàn tất.
