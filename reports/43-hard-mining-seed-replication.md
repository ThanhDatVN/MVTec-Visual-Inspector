# Kiểm chứng hard-mining riêng qua seed mới

Đăng ký ngày05/12/2026 (Asia/Saigon), sau khi biết [R42](42-routing-gradient-factorial.md) cho mining riêng macro0,756727 so control0,718850 và tổ hợp fail gate lợi ích bổ sung. Mục tiêu mới là kiểm độ ổn định training của **mean/hard-mining**, không tiếp tục chọn routing hoặc fraction từ public. Kết quả seed0 đã biết là dữ liệu phát triển, không tính như xác nhận độc lập.

## Thiết kế khóa trước execution

Hai seed mới1/2, mỗi seed ghép `mean_std` với `mean_hm`, cùng initialization, sampler thứ tự original và dropout theo bước. Seed thay đổi initialization, thứ tự original và dropout; giữ nguyên48 fit/8 selection/8 audit originals R33. Phép thử đo biến thiên training, **không** đo bất định chọn tập64 normal hoặc transfer category. Bốn head mới cùng6.838.784 tham số, width256, layer9/17/25/33,500 bước/AdamW/LR/warmup/clip như R41. Easy fraction80%, gradient0,1 cố định từ bước1, stable ties; scoring cosine/sigma4/native/quarter và own validation normal P95 không đổi.

Checkpoint riêng từng arm chọn bằng standard global cosine trên selection8 tại100/200/300/400/500. Chỉ sau khi tất cả selected states được lưu/hash mới mở audit8. Gate learning ratio≤0,6, audit loss≤0,6, spatial-std ratio≥0,05, host RSS≤56GiB và GPU≤60GiB. Full cache56 giữ bit/stride/hash, so từng record R40 khi đổi account; không persist feature thô.

Public stage có thêm hai head seed0 đã khóa để replay **cả control và mining R42**. Raw normal maps/P95 phải replay trước public, hai normal originals/arm/category phải replay trước decode public. Chỉ sau replay metric seed0 all/regular/shift≤1e−10 ở cả hai category mới chấm GT của seed1/2. Cùng264 ID/order/native GT, không đổi mask hoặc chọn threshold.

Primary là lợi ích mining trên **cả hai seed mới**: từng seed macro≥+0,01, worst category≥−0,01, regular/shift macro≥0 so control ghép cặp. Từng seed còn phải qua safeguard so PCA mean R35: macro≥0, worst≥−0,02 và regular/shift macro≥0. Trung bình ghép cặp **chỉ seed1/2** cần macro≥+0,02 với các safeguard cũ. Không dùng seed0 bù seed mới fail, không chọn best seed, không thay fraction. Báo riêng cả3 seed và normal-shift pixel FPR/recall như diagnostic, không suy ra SegF1/ClassF1.

## Tài nguyên và các stage

| Stage | Account | Cap USD | Điều kiện |
|---|---:|---:|---|
| R44 CPU warm | 4 | 0,40 | 624 public-only files từ local SHA manifest, pinned public7B checkpoint; không GPU/decode ảnh |
| R45 paired-seed fit | 4 | 1,90 | R44 completed/stopped/source-audited; hai GPU worker600s, preflight120s, retry0 |
| R46 six-head screen | 4 | 3,20 | Mọi learning/audit/cache gate R45 qua; normal300s/public600s/replay600s/score900s mỗi category, retry0 |
| R47 actual-F7 có điều kiện | 3 | 0,25 | Chỉ sau toàn bộ R46 gate qua và app đóng; một supplier mining seed0 cố định, không chọn seed theo điểm |

Mỗi lượt có SDK gross mới+cap+reserve2≤main cap25, controller/worker slots giữ trước launch. Source account3 chỉ xuất tối đa600MB weights+normal maps đã đóng, egress cap0,05 USD theo live rate; giữ toàn bộ ledgers/gate cũ. Account4 warm tải checkpoint public pinned revision/SHA và hash public dataset, không chuyển token hoặc private split. Dữ liệu/weights/maps chỉ ở private artifacts/volumes; repo chỉ metadata/metric figure.

Trước main fit, timeout bound được ghi rõ cho workload hai seed: lấy R40 four-head-step nhân2 để dự phòng hai lượt CPU→GPU theo sampler khác nhau; công thức normal-only cho480s, cấp600s. Đây là bound bảo thủ từ profile cũ, không gọi là phép đo two-seed mới. Không đổi learning/quality gate hoặc cap. Bốn unit test kiểm seed0 không tham gia pool, pooled gain không che failed seed, macro không che worst-category và safeguard PCA bắt buộc.

Nếu primary R46 qua, R47 dùng đúng `B+0.1*clip(mean_hm_seed0/P95-1,0,3)*(B>=1)`, replay F7 cũ trong R20 order≤1e−10 trước chấm candidate. Gate macro+0,01, worst≥−0,01, regular/shift≥0. Đây là protocol mới, không tái kích hoạt R43 cũ. Nếu fail bất kỳ điều kiện thì không reservation/launch R47. Không promotion/private tự động. Hai category public đã dùng nhiều lần, chưa xác nhận top100.
