# Hai đối chứng support gate sau sum10

08/12/2026, Asia/Saigon. Family R61 được đăng ký và commit trước khi chấm candidate. Dùng lại toàn bộ1084 ảnh public development; đây không phải heldout mới.

| Công thức | Native F16 macro AU-PRO@0,05 | Delta so incumbent | Đủ gate seed0 |
|---|---:|---:|---|
| Sum10, gate cứng B≥1 | 0,688688427 | 0 | Đối chứng replay chính xác |
| Gate mềm clip(B,0,1) | 0,701464660 | +0,012776233 | Có |
| Bỏ gate | **0,701666109** | **+0,012977682** | **Có** |

Cả hai candidate qua điều kiện tăng macro≥0,003, worst-category≥−0,01, regular/shift không giảm và bốn đối chứng lịch sử. Phương án bỏ gate tăng macro regular0,019725695 và shift0,011577661. Vial giảm0,000210226, wallplugs giảm0,000430572; không tuyên bố tất cả category đều tăng. Kiểm tra SHA từng mask và toàn bộ pixel/image counts khớp đối chứng. F32/F16 đều trong sai khác metric0,003 đã khóa.

Quy tắc chọn theo macro chọn **bỏ gate** toàn cục, giữ seed0, clipping PCA3/HM10, hệ số0,1 và mask mạnh độc lập. Giả thuyết gate cứng chặn supplier có ích nhận thêm bằng chứng; public được dùng lại nhiều lần nên chưa suy ra điểm private. Không chọn theo category, không thay gate sau khi đọc kết quả.

Candidate **chưa được triển khai**: phải qua paired seed1/2 và các kiểm tra native/export trước khi tạo archive mới. Bản nộp thử sum10 cũ vẫn giữ nguyên để người dùng có thể nộp lấy điểm. [Kết quả](studies/modal/round61-support-gates/candidates.json), [protocol](../docs/26-support-and-native-probes.md), [xác nhận seed đã đăng ký](../configs/experiments/modal/round63-support-seeds-v1.json).

Cập nhật cùng ngày: [R63 đã qua cả hai seed](53-ungated-seed-confirmation.md), bao gồm toàn bộ contrasts ở cả8 nhóm và phạm vi6 nhóm mở rộng. R64 đang tạo archive thử mới; chưa có điểm private hoặc chốt phương pháp cuối.
