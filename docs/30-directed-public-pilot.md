# Pilot public hữu hạn cho decoder chéo layer

08/12/2026, Asia/Saigon. Chỉ mở R75 nếu cả hai nhóm và hai arm của R74 qua numerical/normal gates. Weights, checkpoint selection và normal P95 được giữ từ R74; không fit lại. Mỗi GPU query replay hai validation normals đầy đủ theo SHA/RMS trước public. Chỉ xử lý114 metal và150 wall public originals đã cache trên account1, không mở private RGB/GT.

Family khóa trước chất lượng mới gồm self/direct × replace/add. Replace dùng đúng công thức thay PCA của R71; add giữ incumbent ungated và thêm `0,1×clip(new−1,0,3)`. Không sweep clip/weight hoặc chọn theo category. Hai arm cùng6,84M parameters, source17 hoặc33, cùng target17, fit48/selection8/audit8,500 steps/mining và initialization; chỉ direction thay đổi. Đây là kiểm tra cơ chế bằng decoder đã có của dự án, không tái lập kiến trúc FGCP.

Mỗi arm phải qua component-vs-global_raw macro≥+0,01 và nonlinear-vs-corresponding-linear macro≥+0,003; cả hai worst-category≥−0,01, regular/shift macro không giảm. Directed còn phải không kém nonlinear self ở cùng safeguards. Mỗi utility candidate cần tăng≥0,003 so incumbent; add cần thêm cùng gate khi so replacement của chính supplier đó. F32/F16≤0,003, incumbent replay≤1e-10 bằng đúng metric/packs/tails đã kiểm chứng trước R75. Chọn utility native-F16 macro cao nhất trong bốn candidate hợp lệ, tie theo config. Không nới gate nếu regression nhỏ hơn ở một subset.

Account1 cap1,7 USD, hai H100540 giây, CPU pack300 giây, controller10800, retry0. Giữ0,2 USD egress và2 USD overhead. Chỉ launch khi R74 đã dừng, toàn bộ calls terminal, không có unknown exposure và live meter+cap+holds≤30. Archive tối đa1GiB; local download kiểm từng member và toàn archive trước scoring.

Đây vẫn là development hai nhóm tái sử dụng. Pilot pass phải qua đủ8 nhóm, paired supplier seeds, actual nativeF16 và mask lineage trước bất kỳ full private mới. [Config](../configs/experiments/modal/round75-directed-public-v1.json).
