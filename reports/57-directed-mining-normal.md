# Decoder phi tuyến self/direct qua kiểm tra normal

08/12/2026, Asia/Saigon. R74 mở sau khi R71/R73 không có eligible pilot. Không mở public RGB/GT hoặc private inputs. Điểm public tuyến tính trước đó không được dùng để thay target, architecture hoặc hyperparameters của profile đã khóa.

Hai arm dùng cùng pointwise decoder6.838.784 parameters và initial tensors: self17→17, directed33→17. Source đơn được đưa vào cả hai input groups, target17 vào cả hai output groups. Cùng48 fit/8 selection/8 audit originals, full native tokens,500 optimizer steps, paired image/dropout order và mining gradient cũ. Đây là đối chứng direction bằng kiến trúc có sẵn, không tái lập MLP của FGCP.

| Nhóm | Self loss đầu/chọn | Directed loss đầu/chọn | Step được chọn, self/direct | Validation normals | F32/F64 score RMS lớn nhất |
|---|---:|---:|---|---:|---:|
| sheet_metal | 0,999376 / 0,083657 | 1,000989 / 0,093512 | 500 / 500 | 19 | 8,07e-7 |
| wallplugs | 0,998365 / 0,082942 | 0,998565 / 0,091602 | 500 / 500 | 33 | 8,76e-7 |

Checkpoint selection chỉ dùng selection8 normals. Sau khóa weights, cả hai arm/hai nhóm qua audit loss/collapse gates. Toàn bộ52 validation/good ngoài fit dùng P95; warm teacher repeat chính xác. F64 oracle dùng explicit pointwise equations trên128 tokens ở mỗi trong ba validation originals mỗi nhóm; mọi RMS dưới gate1e-4. Fixture explicitF32 so forward gốc sai khác0. Oracle bypass các castF32 bên trong mixer gốc khi tính referenceF64, không gọi một module đã cast một phần rồi coi là toànF64.

206 teacher forwards và toàn profile hoàn tất546,88 giây trên một H100. Host RSS lớn nhất25,39GiB, VRAM17,29GiB, dưới gate56/60GiB. Fixed checkerboard2/4/8 và lighting1,05 được lưu riêng để mô tả; không dùng chúng để chọn lại model hoặc thay AU-PRO. Normal pass chỉ mở [R75 public pilot](../docs/30-directed-public-pilot.md), chưa cấp private eligibility.

Root/worker đều SUCCESS, app đã dừng, source checks đầy đủ. Meter account1 lúc đóng25,32393478 USD; cap profile1,35 USD và hold public1,7 đã đăng ký từ trước, cùng egress0,2 và overhead2 trong trần30. Số meter có thể điều chỉnh và không phải invoice riêng của profile.

[Config](../configs/experiments/modal/round74-directed-mining-normal-v1.json), [kết quả](studies/modal/round74-directed-normal/result.json), [normal profile metal](studies/modal/round74-directed-normal/sheet_metal/profile.json), [normal profile wall](studies/modal/round74-directed-normal/wallplugs/profile.json), [protocol](../docs/29-directed-mining-normal.md).
