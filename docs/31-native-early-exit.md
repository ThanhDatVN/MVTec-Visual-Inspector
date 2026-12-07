# Bỏ phần backbone không dùng khi lấy feature trung gian

08/12/2026, Asia/Saigon. Nguồn [EVA trong timm1.0.30](https://github.com/huggingface/pytorch-image-models/blob/v1.0.30/timm/models/eva.py) cho thấy `forward_intermediates` mặc định `stop_early=False`; khi bật cờ, vòng lặp block dừng sau intermediate cuối được yêu cầu. Native7B của dự án dùng lớp EVA này. Wheel PyPI đã đọc local có module SHA256 `a8c9807ef5e8dabc725c1e2a89439760a900d6af6cdafefea18fc121173643a2`, được kiểm lại trên runtime trước probe. Không suy hành vi7B từ lớp VisionTransformer khác.

R76 dùng đúng một validation/good ngoài fit ở mỗi trong8 nhóm, toàn bộ đã cache trên account4. So full/early cho hai index sets:9/17/25/33 của grouped reconstruction và17 của single-target self. Cùng image preprocessing, weights, dtype, RoPE, normalization và thứ tự call. Hai repetitions, CUDA synchronize quanh toàn feature helper; repetition thứ hai dùng so warm runtime. Tất cả giá trị feature/grid phải khớp chính xác, không chỉ metric gần nhau. Mỗi mode còn cần median speedup≥1,1 và worst≥0,95 trước khi coi là có lợi trong profile này.

Một H100180 giây, controller1800, retry0, cap0,30 USD. Tách0,30 từ research hold trước, giữ2,45 USD future/legacy,0,30 USD prior public download và2 USD overhead; cộng meter live≤30. Không fit, mở public RGB/GT hoặc private input. Helper mới là opt-in; không sửa các file đã khóa SHA hoặc archive đang xuất. Normal exactness không thay các full-public/native/seed gates cần cho một model mới.

[Config](../configs/experiments/modal/round76-early-exit-v1.json), [helper](../scripts/modal_native_early_exit.py).
