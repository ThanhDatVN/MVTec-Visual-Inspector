# Đối chứng giữ PCA khi thêm supplier mới

08/12/2026, Asia/Saigon. Đăng ký trước khi mở quality metrics của R71. R66/R68/R71 giữ nguyên protocol thay supplier PCA; phép thử này là một family tiếp theo riêng, không sửa gate cũ.

Kinh nghiệm R44–R48 cho thấy component mạnh chưa chắc cải thiện utility. Mining thay PCA từng thất bại trong F7, trong khi tail calibration và phép cộng giữ cả hai nguồn sau đó cải thiện trên tám nhóm. Vì thế kết quả thay PCA không đủ để kết luận supplier mới không có thông tin bổ sung. Kiểm tra này tận dụng264 public maps đã được tính; không chạy thêm GPU, không fit hoặc dùng private.

Chỉ mở đúng một candidate nếu R71 qua replay/legacy gate và ít nhất một supplier qua component-vs-global_raw, mọi matched component contrast và quantization. Chọn supplier có component native-F16 macro cao nhất, tie theo thứ tự gốc. Việc chọn không xem additive utility. Nếu không supplier nào đủ điều kiện, nhánh này dừng mà không chấm phép cộng.

Giữ nguyên incumbent ungated, cộng thêm `0,1×clip(new_supplier−1,0,3)` trên quarter grid trước nội suy native. Hệ số và clip mượn chính nhánh PCA đã xác nhận, không sweep. Mask giữ nguyên. Candidate cần macro tăng≥0,003, worst-category≥−0,01 và regular/shift macro không giảm so incumbent; đồng thời qua cùng gate khi so với phép thay PCA của chính supplier đó. Sai khácF32/F16≤0,003; incumbent replay≤1e-10. Đây vẫn là hai nhóm development đã dùng nhiều lần; chỉ pass pilot mới mở full-eight và paired-seed confirmation có ngân sách riêng.

[Config R73](../configs/experiments/modal/round73-additive-native-v1.json). Nếu R71 đã có winner thì không thay nó bằng R73 trừ khi phép thử bổ sung vượt cả hai gate; không lấy metric đẹp nhất ngoài quy tắc đã đăng ký.

Lần gọi evaluator R71 đầu tiên dừng ở kiểm dtype trước khi ghi bất kỳ category metrics nào. `postprocess_map` trả containerF64 dù nội suy quarter-grid dùng các giá trị biểu diễn đúng bằngF32. Adapter thực thi riêng chỉ lưuF32 sau khi `array_equal` xác nhận từng giá trị không đổi, nếu không khớp thì dừng. Mã evaluator/paired PRO gốc, công thức, sampling, thresholds và mọi gate giữ nguyên; adapter có SHA riêng trong receipt. R73 dùng cùng adapter. Fixture kiểm cả việc giữ chính xác số/F16 và từ chối làm tròn dữ liệu không biểu diễn được.

Rà lại nguồn cho thấy vẫn cần phân biệt phạm vi kết luận. [Fault-Guided Cross-Layer Prediction](https://arxiv.org/html/2611.08140v1) dùng MLP và cosine residual; ridge tuyến tính hiện tại chỉ kiểm tra một cơ chế hẹp hơn. Bài cũng tách high-pass của image score khỏi pixel localization, nên không có cơ sở bê high-pass sang map AU-PRO. [DPLM-AD](https://arxiv.org/html/2611.35541v1) có thêm raw-feature-guided diffusion; family hiện tại kiểm debias/local subspace, chưa kiểm diffusion. [HiFRA-AD](https://www.mdpi.com/2073-8994/18/11/1922) nhấn mạnh crop calibration, nhưng probe ROI2x trên đúng teacher ở đây đã fail. Các nhánh này chưa tự đủ bằng chứng để chạy full hoặc tuyên bố đã tái lập toàn bài.
