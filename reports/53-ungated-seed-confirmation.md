# Công thức bỏ gate qua xác nhận paired seeds

08/12/2026, Asia/Saigon. R63 chỉ chấm cache, không fit hoặc inference GPU lại. Candidate được khóa từ R61 trước khi xem seed1/2: `B+0,1*(clip(PCA−1,0,3)+clip((HM−q95)/width,0,10))`, áp dụng toàn cục, deployment seed0 và mask mạnh gốc.

| Seed | Incumbent hard-gate macro | Ungated macro | Delta | Category giảm nhiều nhất |
|---|---:|---:|---:|---:|
| 1 | 0,687945436 | 0,700741740 | +0,012796304 | −0,001001216 |
| 2 | 0,688030440 | 0,700743329 | +0,012712889 | −0,000643910 |

Cả hai seed qua primary và bốn contrast lịch sử trên cả8 nhóm và phạm vi6 nhóm mở rộng. Primary yêu cầu macro tăng≥0,003, không category nào giảm quá0,01, regular/shift macro không giảm. Seed1 regular/shift tăng0,019703325/0,011369998; seed2 tăng0,019512871/0,011300550. Replay hard-gate incumbent chính xác trước candidate mỗi task. Sai khác F32/F16 qua gate0,003 và mọi mask SHA/counts khớp.

Root và toàn bộ16 CPU workers thành công; app đã dừng. Account4 meter lúc đóng23,28322108 USD, vẫn giữ dự phòng2 USD cùng các hold đã đăng ký. Public1084 originals vẫn là development đã dùng lại; seed confirmation không tạo ra một holdout dataset mới hoặc chứng minh điểm private.

Candidate seed0 đã đủ điều kiện để tạo **bản nộp thử ungated**, qua proof actual native public và8 fixture Linux/Windows trước full render. R64 dùng lại private component packs đã kiểm chứng, chỉ CPU, cap0,7 USD; giữ nguyên archive sum10 cũ. Những hướng nghiên cứu normal-only tiếp theo vẫn tách riêng, không dùng chất lượng private để chọn model.

[Kết quả R63](studies/modal/round63-support-seeds/result.json), [qualification](studies/modal/ungated-public-qualification.json), [R61](51-support-gate-comparison.md), [R64 config](../configs/experiments/modal/round64-ungated-export-v1.json).
