# Residual có hiệu chuẩn biên độ và mô hình normal

Đăng ký ngày04/12/2026, Asia/Saigon, sau R34–R36. Giữ nguyên weights pointwise R33, feature9/17/25/33 và native geometry. Thay scoring để kiểm hai hạn chế: cosine bỏ biên độ; residual của các kênh có phân bố normal khác nhau. Đây là phép thử trên hai nhóm development đã dùng, không là xác nhận độc lập.

## Cơ sở và điều chưa được chứng minh

[EfficientAD](https://arxiv.org/abs/2303.14535v3) dùng student–teacher và giới hạn khả năng student bắt chước ngoài normal; bản WACV cũng hiệu chuẩn hai map bằng quantile validation. [PaDiM](https://arxiv.org/abs/2011.08785v1) mô hình normal bằng Gaussian của patch embedding. [Dinomaly](https://arxiv.org/abs/2405.14325v5) nhấn mạnh reconstruction lỏng và noisy bottleneck. Các nguyên lý này gợi ý tách scorer/distribution khỏi capacity. R37 dùng residual của decoder đã có, pooled diagonal variance và normal P95; không triển khai PaDiM per-location/full covariance hay EfficientAD teacher/student/autoencoder. Không suy ra điểm AD2 từ metric/dataset trong bài.

R34 cho thấy group feature đã giải thích phần lớn gain metal nhưng hồi quy wall shift. R36 chứng minh component tốt hơn chưa đủ khi fusion chỉ boost tại B≥1. R37 không tự mở rộng support hoặc sửa F7; trước tiên kiểm residual có tín hiệu tốt hơn trên cả hai nhóm không.

## Protocol đã khóa

[Cấu hình](../configs/experiments/modal/round11-residual-scoring-v1.json), cap4 USD, account3. Chỉ48 fit-original cũ để fit scalar dương mỗi group `alpha=sum(f*p)/sum(p²)`. Không fit alpha theo ảnh test. L2 thô không phù hợp vì loss cosine không ràng buộc biên độ prediction; L2 giữa unit vectors chỉ là2×cosine distance.

Control: cosine R33 không đổi. Mechanism control: `mean(r²)` với `r=f-alpha*p`. Primary: `mean((r-mu)²/(0.9*var+0.1*mean(var)))`, residual mean/variance fit pooled normal, F64 moments và F32 scoring. Cùng mean hai group, native resize/crop/sigma4/quarter; mỗi arm có P95 từ validation normal riêng. Không quét shrinkage hoặc chọn model theo category.

Normal gates: alpha/variance finite/positive; selected8 và audit8 mean score không quá3×fit mean ở cả hai candidate; cosine P95 relative error≤1e−6 và mọi normal cosine map RMS≤1e−5 so R33; peak≤60GiB. Các ảnh này đã được dùng trong nghiên cứu cũ, nên gate không là holdout toàn pipeline mới. Chỉ khi hai nhóm qua gate mới mở public RGB.

Public được tạo một shared forward pass để giảm teacher cost, không gradient/optimizer. Trước khi chấm GT candidate, cả hai control cosine all/regular/shift phải replay R33≤1e−10. Primary so cosine cần macro+0,01, worst≥−0,01, regular/shift macro không giảm; đồng thời so PCA anchor macro+0,015/worst≥−0,02; so R35 mean macro≥0/worst≥−0,02; so aligned-L2 macro+0,003/worst≥−0,01. Mọi gate giữ regular/shift không giảm. Aligned-L2 là đối chứng cơ chế, không tự thay primary sau khi đọc kết quả.

Preflight CPU120s; fit+normal GPU600s/category; public GPU600s/category; replay CPU400s/category; candidate score CPU900s/category; controller18000s. Không retry/tái dùng slot; tối đa hai worker mỗi stage. SDK gross mới+cap+reserve2≤25. Không bật early-stop/cache mới trong numerical path, giữ supplier R33 để replay; không mask/F1/fusion/private/production.

[Literature audit](studies/modal/round11-literature-audit.json) phân biệt nội dung nguồn và suy luận của dự án. Đăng ký thêm [R38 có điều kiện](../configs/experiments/modal/round11-conditional-fusion-v1.json) trước khi đọc quality R37: chỉ primary residual_z qua đủ bốn gate, app đóng và source/receipt đúng mới mở CPU actual-F7 riêng, cap0,25 USD. Nếu R37 không qua, không tạo reservation/launch R38 và không thay primary bằng aligned-L2 sau kết quả. Trước R38 vẫn phải replay F7 cũ đúng thứ tự R20≤1e−10.
