# Hai đối chứng spatial refinement bằng CPU

08/12/2026, Asia/Saigon. Sau các family PCA/decoder, R78 kiểm một can thiệp toàn cục trên continuous map ungated đã xác nhận. Không fit hoặc inference GPU thêm. Family gồm uniform và RGB-guided random walk trên quarter grid, giữ nguyên native interpolation và binary masks.

Cả hai dùng valid5×5 neighbors, gồm self, alpha0,5 và3 bước với fidelity anchor về score ban đầu. Uniform có trọng số1; RGB có trọng số `1/(1+||rgb_p-rgb_q||²/0,1²)`. RGB gốc được kiểm SHA rồi resizeINTER_AREA đến grid, chia255 thànhF32. Sigma0,1 và mọi hằng số được khóa trước public metrics, không học theo category. Tích lũy dy/dx theo thứ tự cố định bằng các phépF32 riêng; dùng rational affinity để tránh phụ thuộc xấp xỉ hàm exponential của runtime. Không thay nhánh mask hoặc threshold.

[DPLM-AD](https://arxiv.org/html/2611.35541v1) cung cấp ý tưởng graph refinement có fidelity anchor. R78 là kiểm tra RGB guidance riêng của dự án; bài gốc dùng feature guidance. Đối chứng uniform tách tác dụng làm mượt khỏi tác dụng guidance. Các toán tử convex phải giữ constant/range và hữu hạn; fixture độc lập dùng dense graphF64 để kiểm công thức sparseF32. Tám normals ngoài fit kiểm thêm operator và runtime, không chọn tham số từ chúng.

Trước candidate, replay toàn bộ1084 originals bằng paired PRO phải khớp incumbentF16≤1e-10; mọi PNG SHA/counts khớp reference. Hai candidate được đánh giáF32/F16 ở kích thước gốc. Mỗi candidate cần macro tăng≥0,003, worst-category≥−0,01, regular/shift macro không giảm và qua cả bốn contrastR21 cũ. RGB cần thêm cùng gate so uniform để biện minh guidance. Sai khácF32/F16≤0,003. Chọn một công thức toàn cục theo macro, tie ưu tiên uniform.

Seed0 pass chưa đủ cho full export: cần paired supplier seeds1/2 trên cả8 nhóm/phạm vi6 mở rộng, cùng gates, mask replay và nativeF16 fixtures Windows/Linux. Không dùng chất lượng hoặc điểm private để chọn phương pháp. [Config](../configs/experiments/modal/round78-spatial-diffusion-v1.json).
