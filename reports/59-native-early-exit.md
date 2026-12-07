# Dừng backbone sớm giữ chính xác feature

08/12/2026, Asia/Saigon. R76 dừng trước khi nạp model vì cache account4 thiếu một normal RGB. Attempt4,61 giây và toàn reservation0,30 USD được giữ trong lịch sử. R77 chuyển đúng tar31.283.200 bytes đã dùng ở R60, kiểm lại cùng tám input IDs/SHA, rồi khôi phục vào prefix cache riêng. Những gate và hàm probe R76 giữ nguyên.

64 teacher forwards trên tám validation/good originals hoàn tất80,96 giây. Tất cả feature values và grid khớp chính xác ở cả hai repetitions/modes. `timm1.0.30` EVA module SHA được kiểm trên runtime, cùng weights, native preprocessing, BF16/RoPE và normalization gốc.

| Index set | Median warm speedup | Worst category speedup | Numerical/runtime gate |
|---|---:|---:|---|
| 9/17/25/33 | 1,1533× | 1,1340× | PASS |
| 17 | 1,9810× | 1,9444× | PASS |

Timing có CUDA synchronization quanh toàn feature helper; không gồm model loading, PNG decoding hoặc head/postprocessing. Đây là số đo trên tám normals, chưa phải tốc độ toàn hệ thống. Helper opt-in chỉ đặt `stop_early=True`, vẫn giữ toàn bộ weights trong model. Các worker lịch sử và archive hiện tại giữ nguyên.

Root/worker SUCCESS, app đã dừng, gross meter account4 lúc đóng23,99340592 USD. Cap R77 là0,30 USD; envelope R76 vẫn được giữ đầy đủ. Không fit, mở public RGB/GT hoặc private input. Normal exactness không thay actual full-public/native/seed gates của một model mới.

[Kết quả](studies/modal/round77-early-exit-recovery/result.json), [helper](../scripts/modal_native_early_exit.py), [protocol](../docs/31-native-early-exit.md), [nguồn EVA đúng phiên bản](https://github.com/huggingface/pytorch-image-models/blob/v1.0.30/timm/models/eva.py).
