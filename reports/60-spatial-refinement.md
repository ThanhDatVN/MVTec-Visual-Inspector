# Spatial refinement không vượt incumbent ungated

08/12/2026, Asia/Saigon. R78 dùng local CPU, không fit hoặc inference GPU mới. Family uniform/RGB được đăng ký trước metrics; radius2, alpha0,5,3 iterations và color sigma0,1 cố định. Tám normals qua constant/range/finite preflight; sparseF32 khớp denseF64 oracle trên fixture độc lập. Replay cả1084 public originals khớp incumbent chính xác từng nhóm/subset và mọi PNG SHA/counts giữ nguyên.

| Phương pháp | NativeF16 macro | Delta so ungated | Category giảm nhiều nhất | Eligible |
|---|---:|---:|---:|---|
| Incumbent ungated | 0,701666109 | — | — | Đã xác nhận |
| Uniform | 0,696234482 | -0,005431627 | can -0,039164291 | Không |
| RGB | 0,701314865 | -0,000351243 | can -0,014147803 | Không |

Uniform giảm cả regular/shift macro0,004892/0,005442. RGB tăng regular0,000334 nhưng giảm shift0,000435. Cả hai fail primary macro≥+0,003, worst-category≥-0,01 và regular/shift không giảm. Sai khácF32/F16 lớn nhất5,47e-5/3,56e-5, dưới gate0,003; mask SHA/counts khớp. Các gate số học và bốn contrast lịch sử đều qua; đối chứng incumbent mạnh hơn quyết định dừng.

RGB thắng uniform0,005080 macro và qua gate added-benefit. Guidance bảo toàn thông tin tốt hơn làm mượt đều trong family này, nhưng chưa đủ vượt map gốc. Rice/vial/wallplugs được lợi trong khi can/fabric/fruit_jelly giảm. Không dùng các dấu delta này để bật/tắt operator theo category hoặc quét sigma/radius sau kết quả.

Kết quả phù hợp với chẩn đoán nhiều lỗi can rất nhỏ: làm mượt có thể làm mất phần tín hiệu còn lại. Đây là diễn giải development, chưa chứng minh nguyên nhân hay phủ định feature-guided diffusion của bài DPLM-AD; R78 kiểm RGB guidance bằng kernel riêng. Không candidate nào mở seed confirmation hoặc private export. Giữ bản thử ungated đủ8 nhóm/paired seeds.

[Protocol](../docs/32-spatial-refinement.md), [config](../configs/experiments/modal/round78-spatial-diffusion-v1.json), [replay](studies/modal/round78-spatial-diffusion/replay.json), [metrics/gates](studies/modal/round78-spatial-diffusion/candidates.json), [normal preflight](studies/modal/round78-spatial-diffusion/preflight.json).
