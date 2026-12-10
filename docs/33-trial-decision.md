# Quyết định kỹ thuật cho bản nộp thử hiện tại

Cập nhật sau lượt nộp: [báo cáo61](../reports/61-ungated-server-results.md) ghi điểm server 08/12/2026; [kế hoạch34](34-post-server-results-and-next-work.md) phân biệt feedback đã đọc với các thử nghiệm tương lai. Quyết định và số liệu public trước nộp dưới đây được giữ nguyên.

08/12/2026, Asia/Saigon. Chọn công thức ungated seed0 đã xác nhận trên đủ8 nhóm, không dùng chất lượng private để chọn phương pháp. Public development đã được tái sử dụng nhiều vòng; các con số dưới đây chưa phải điểm server.

| Hướng | Bằng chứng quyết định | Quyết định |
|---|---|---|
| Bỏ hard support gate | NativeF16 macro0,688688→0,701666; seed1/2 cùng qua primary/bốn contrast trên8 nhóm và6 nhóm mở rộng | Dùng cho bản thử |
| Debias/rank/local subspace | Debias cùng rank chỉ+0,000261 component; phần hơn raw expanded ở EV99 chỉ0,000240. Local debiased vẫn dưới global cùng rank | Dừng family đã đăng ký |
| Directed ridge33→17 | Utility macro+0,005016 nhưng wallplugs-0,012999, vượt safeguard-0,01 | Không mở full-eight |
| Nonlinear self/direct mining | Normal/numerical pass; bốn utility candidate đều fail. Add tốt nhất chỉ+0,001794, wall component vẫn giảm mạnh | Không mở full-eight |
| Uniform/RGB diffusion | Macro-0,005432/-0,000351, can giảm quá safeguard. RGB thắng uniform nhưng chưa thắng incumbent | Không mở seed/private |
| EVA early exit | Cùng feature/grid chính xác ở8 normals; warm feature speedup1,153×/1,981× | Giữ helper opt-in; cần actual gates khi tích hợp model mới |

Bản thử có một công thức toàn cục, cùng PCA/mining tails và mask mạnh gốc. Private component caches đã được tính đầy đủ bằng các backend được xác nhận; thay support gate chỉ cần CPU render toàn bộ 4.090 originals. Archive mới đã qua checker chính thức, readback đủ 8.180 members, toàn archive SHA và render/input lineage trên cloud lẫn local; trạng thái **READY** được ghi trong [báo cáo bàn giao](../reports/55-ungated-trial-submission.md).

Các kiểm tra tiếp nhận gồm598 CPU tests, lint phần thay đổi, publication audit trên cả history mới và SHA của source/metadata được khóa. Không đưa RGB, GT, vendor weights hoặc prediction archives vào Git/HF source backup. Private HF bundle được tải lại, kiểm SHA và thử restore HEAD thực tế. GitHub push dùng remote người dùng chỉ định, qua bước đăng nhập của chủ tài khoản.

Kết luận áp dụng cho các family đã đăng ký. Những cơ chế khác cần protocol và đối chứng riêng. Các kết quả âm ở đây không chứng minh mọi cross-layer predictor, ROI hoặc feature-guided graph đều thất bại. Vòng hiện tại bàn giao bản thử mạnh nhất đã vượt đủ qualification; điểm web sau đó được dùng để báo cáo kết quả của bản đã khóa.

[Ungated seed confirmation](../reports/53-ungated-seed-confirmation.md), [matched family](../reports/56-matched-native-family.md), [nonlinear pilot](../reports/58-directed-public-pilot.md), [early exit](../reports/59-native-early-exit.md), [spatial refinement](../reports/60-spatial-refinement.md).
