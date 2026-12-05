# Input routing và phân bổ gradient trên normal cache đầy đủ

Đăng ký ngày05/12/2026, Asia/Saigon, tiếp theo các scoring rule R37/R39 đã fail. Bốn head cùng6.838.784 tham số, cùng state initialization, feature9/17/25/33 và cosine inference: mean_std, split_std, mean_hm, split_hm (primary). Split first projection128+128 giữ cùng ma trận/bias, mỗi nửa đọc một group. Hard-mining chọn chính xác floor80% token dễ mỗi group/ảnh, stable ties, giảm gradient còn0,1 từ step1; forward loss giữ như global cosine. Các tham số này khóa trước train/public, không chọn arm theo category.

## R40: normal-only numerical và full-cache gate

[Protocol](../configs/experiments/modal/round13-cache-smoke-v1.json), cap1 USD/account3. Preflight CPU120s, hai H100 profile300s, controller3600s, không retry. SDK gross mới+cap+reserve2≤25. Chỉ48 fit+8 selection originals cũ; audit8, validation và public không mở. Temporary6 steps/head bị bỏ, không dùng làm init của lượt train thật.

CPU F32 cache giữ strides, CUDA roundtrip mọi group phải bit-equal và cùng strides; SHA trên physical dense bytes kèm shape/stride. Không pin lại cả cache hoặc ghi feature blobs xuống volume. Đo đầy đủ56-original RAM, teacher fill, chuyển CPU/GPU, four-head steps và selection8. Gate RSS≤56GiB, VRAM≤60GiB, max3 measured warmed four-head step≤1,5s. Ba bước đầu warm, không chọn best timing.

GPU fixture kiểm lower-error stable ties, forward hard-mining không đổi, gradient prediction đúng weight, routing trùng khi hai group bằng nhau và split nhạy với antisymmetric change. Initial state keys/values và parameter count của bốn head phải trùng. So reference mean decoder với cached/new mean route phải loss/gradient/one-AdamW-update max-abs0. Không nới numerical gate nếu fail.

Sau khi profile hoàn tất/stopped/source-audited mới tính timeout/cap và đăng ký main training500 steps. Training và conditional calibration/public dùng envelope riêng với SDK guard mới; không tái dùng reservation. Nếu không đủ ngân sách hoặc normal gate fail thì không mở stage sau. Primary cần vượt retrained mean_std và balanced PCA mean, cùng safeguards regular/shift/worst-category; các mức sẽ khóa trong main protocol trước training. Không có promotion/mask/private trong normal smoke này.

## R40 hoàn tất và đăng ký main trước training

R40 PASS. Cache56 target29,777/33,469GiB có actual peak RSS35,771/39,461GiB, peak VRAM17,381/17,930GiB. Tất cả CUDA roundtrip giữ bit/stride. Loss/gradient/one-AdamW-update error0. Kernel hard-mining forward/gradient error0, stable ties đúng; equal-group projection error0; antisymmetric mean-change4,44e−16/split-change0,29755. Bốn head cùng state và6.838.784 tham số. Không có audit/validation/public RGB và temporary weights bị bỏ.

Fill112,202/115,634s; max warmed four-head update0,163274/0,173669s, selection8/all4 head0,755985/0,810685s. Công thức `ceil60(60+1.25*(fill+500*step+7*selection8+8*teacher_RGB_max))` cho required360s; main cấp600s để có thêm margin, soft-stop trước45s. Đây là profile cache đầy đủ và normal step, chưa là accuracy hay speedup full pipeline đã đo.

[R41 fit](../configs/experiments/modal/round13-four-head-fit-v1.json), cap1,90 USD: cùng500 steps, LR2e−4/warmup25/cosine decay0,1, AdamW wd1e−4, clip1. Mọi head chọn checkpoint độc lập bằng standard normal-global-cosine trên selection8 ở100/200/300/400/500. Chỉ sau khi bốn selected states được save/hash mới mở audit8; ratio selected/initial≤0,6, audit loss≤0,6, spatial std ratio≥0,05, RSS≤56/VRAM≤60. Control draw/exposure phải khớp R33; state difference so historical pointwise được báo, không mặc định0.

[R42 screen](../configs/experiments/modal/round13-four-head-screen-v1.json), cap có điều kiện2,80 USD, chỉ sau R41 completed/all normal gates/source-audited/stopped và SDK gross mới+cap+2≤25. Cached historical pointwise all/regular/shift phải replay≤1e−10 trước mở public RGB mới. Bốn head dùng cùng cosine/sigma4/native/quarter và own validation-normal P95; replay hai normal maps/arm trước public. Chấm đủ264 ảnh với cùng ID/order/GT. Primary split_hm cần macro+0,01/worst≥−0,01 so retrained mean_std và so frozen historical cosine; so PCA mean macro≥0/worst≥−0,02; so mỗi single-mechanism arm macro+0,003/worst≥−0,01. Mọi gate regular/shift macro không giảm. Factorial interaction chỉ mô tả; không chọn lại primary sau public.

[R43 actual-F7 có điều kiện](../configs/experiments/modal/round13-conditional-fusion-v1.json), cap0,25 USD, chỉ primary R42 qua mọi gate và app đóng mới mở. Candidate duy nhất giữ policy boost0,1/clip3/B≥1, thay supplier bằng split_hm normal-calibrated. Nếu primary fail thì không tạo reservation/launch F7. Đây đều là development hai nhóm/seed0; không promotion/mask/private tự động.
