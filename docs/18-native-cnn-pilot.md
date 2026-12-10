# Pilot CNN ở độ phân giải gốc

Ngày đăng ký: **03/12/2026**, sau khi screen mask tám category thất bại. Metric của CNN native
mới chưa được đọc. Protocol: [native-cnn-pilot-v1.json](../configs/experiments/modal/native-cnn-pilot-v1.json).

Workspace 3, trần 4 USD, hai category sheet_metal và wallplugs. Hai biến thể dùng cùng WRN50-2
ImageNet V1 đã pin ở M01, layer2 512 chiều, pooling 3×3, cùng 64 ảnh normal theo hash ID và
bank 10.000 vector. Mỗi ảnh đóng góp 1024 vị trí trên cùng lattice chuẩn hóa 16×64; greedy
coreset dùng projection 128 chiều để chọn mẫu, khoảng cách vẫn dùng đủ 512 chiều. Seed 0.

Khác biệt chính: ảnh resize long-side 1280 hoặc giữ native. Pilot đầu dùng forward toàn frame
để tránh thêm sai lệch biên tile. Trước test, probe ảnh normal train/validation lớn nhất;
vượt 20 GiB VRAM hoặc OOM thì dừng phép thử feasibility, không tự giảm độ phân giải.

Giữ sigma smoothing 4 pixel native cho cả hai biến thể. Chuẩn hóa P95 từ normal validation và
max-fuse với cùng map DINO M02 đã kiểm SHA; mask rule v5 không đổi. Fit cả hai bank và lưu
checkpoint trước khi mở test. Báo regular/shift/all, pooled native SegF1, ClassF1, AU-PRO và
bootstrap paired theo vật thể. Không chọn lại threshold hay policy theo public metric.

Đây là pilot subset một seed. Đối chứng resize1280 mới có cùng layer/bank/subset để đo tác động
resolution; không coi nó là tái lập WRN full-bank cũ. Điểm M02 full-bank được ghi riêng làm
anchor. Thắng đối chứng subset chưa đủ chứng minh cải thiện v6 hoặc thứ hạng benchmark.

Giai đoạn chuẩn bị chỉ tải checkpoint, public data khớp manifest và map DINO bất biến. Mã tính
CNN/đánh giá phải được commit trước khi bật action GPU; chuẩn bị data không sinh metric test.

## Thực thi và kiểm chứng

Mã mô hình được khóa ở commit `4030d90`, sau protocol `570a4df`. Lần đầu đánh giá CPU dừng vì
đường dẫn tương đối bị resolve dưới `/root`. Bản sửa `24f9b9e` chỉ chuyển sang đường dẫn recipe
đã mount ở `/workspace`; không đổi bank, dự đoán GPU hay phép tính. Các receipt hoàn tất được
tái sử dụng, reservation và lỗi cũ được giữ lại.

[Báo cáo pilot](../reports/20-native-cnn-pilot.md) được tạo từ receipt, có đối chứng subset và
anchor full-bank M02 riêng. Script `modal_native_cnn_artifact_audit.py` tải mask/bank vào thư mục
`artifacts/` bị Git bỏ qua, kiểm SHA bank, hình học PNG native và tính lại toàn bộ count theo ảnh
trên ground truth local đúng manifest. Chỉ metadata/count/checksum được lưu trong báo cáo.
