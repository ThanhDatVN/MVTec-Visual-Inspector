# Input routing và phân bổ gradient trên normal cache đầy đủ

Đăng ký ngày05/12/2026, Asia/Saigon, tiếp theo các scoring rule R37/R39 đã fail. Bốn head cùng6.838.784 tham số, cùng state initialization, feature9/17/25/33 và cosine inference: mean_std, split_std, mean_hm, split_hm (primary). Split first projection128+128 giữ cùng ma trận/bias, mỗi nửa đọc một group. Hard-mining chọn chính xác floor80% token dễ mỗi group/ảnh, stable ties, giảm gradient còn0,1 từ step1; forward loss giữ như global cosine. Các tham số này khóa trước train/public, không chọn arm theo category.

## R40: normal-only numerical và full-cache gate

[Protocol](../configs/experiments/modal/round13-cache-smoke-v1.json), cap1 USD/account3. Preflight CPU120s, hai H100 profile300s, controller3600s, không retry. SDK gross mới+cap+reserve2≤25. Chỉ48 fit+8 selection originals cũ; audit8, validation và public không mở. Temporary6 steps/head bị bỏ, không dùng làm init của lượt train thật.

CPU F32 cache giữ strides, CUDA roundtrip mọi group phải bit-equal và cùng strides; SHA trên physical dense bytes kèm shape/stride. Không pin lại cả cache hoặc ghi feature blobs xuống volume. Đo đầy đủ56-original RAM, teacher fill, chuyển CPU/GPU, four-head steps và selection8. Gate RSS≤56GiB, VRAM≤60GiB, max3 measured warmed four-head step≤1,5s. Ba bước đầu warm, không chọn best timing.

GPU fixture kiểm lower-error stable ties, forward hard-mining không đổi, gradient prediction đúng weight, routing trùng khi hai group bằng nhau và split nhạy với antisymmetric change. Initial state keys/values và parameter count của bốn head phải trùng. So reference mean decoder với cached/new mean route phải loss/gradient/one-AdamW-update max-abs0. Không nới numerical gate nếu fail.

Sau khi profile hoàn tất/stopped/source-audited mới tính timeout/cap và đăng ký main training500 steps. Training và conditional calibration/public dùng envelope riêng với SDK guard mới; không tái dùng reservation. Nếu không đủ ngân sách hoặc normal gate fail thì không mở stage sau. Primary cần vượt retrained mean_std và balanced PCA mean, cùng safeguards regular/shift/worst-category; các mức sẽ khóa trong main protocol trước training. Không có promotion/mask/private trong normal smoke này.
