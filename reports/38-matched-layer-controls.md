# Đối chứng cùng feature, dữ liệu và chẩn đoán hồi quy

Đăng ký ngày04/12/2026, Asia/Saigon, tiếp theo R33. User yêu cầu phân tích nguyên nhân và kiểm chứng giải pháp. Hai nhóm development cũ sheet_metal/wallplugs, một seed; không phải xác nhận độc lập/private rank.

## Các câu hỏi chưa được cô lập

R33 pointwise tăng metal0,633851→0,783667 nhưng giảm wall0,682830→0,654032. Attention giảm thêm ở cả hai nhóm. Chưa đủ cơ sở quy gain metal cho decoder vì representation9/17/25/33, số ảnh48 thay64, smoothing và scoring cùng khác PCA anchor.

[Protocol R34](../configs/experiments/modal/round9-layer-controls-v1.json) khóa năm nhánh PCA: anchor64/sigma0, cùng anchor/sigma4/thang cũ, anchor/sigma4/hiệu chuẩn lại, last38/39-PCA48/sigma4 và group9/17+25/33-PCA48/sigma4. Hai PCA48 dùng đúng48 R33 fit originals, EV0,99/F64 và cùng policy calibration. Các chênh lệch tuần tự kiểm smoothing, calibration, số ảnh và feature supplier; so group-PCA với pointwise vẫn là quality comparison giữa hai scoring rule khác nhau.

Primary group48−late48 macro≥0,01, worst≥−0,02, regular/shift không giảm; đồng thời group48−anchor macro≥0,015, worst≥−0,02, regular/shift không giảm. Các control khác dùng giải thích, không chọn winner/category sau public.

## Replay và chẩn đoán nguyên nhân

Trước GPU mới, CPU phải replay chính xác R33 pointwise/contextual/PCA all/regular/shift≤1e−10 từ maps đã khóa, SHA/GT/ID/order được kiểm. Fixed normalized score≥1 được dùng riêng để đếm TP/FP/FN, tách normal/anomalous và regular/shift. FP trên ảnh lỗi chia khoảng cách GT≤4/≤16/≤64/>64 native pixels. Đây là GT-privileged diagnostic, không là morphology mới, server SegF1/ClassF1, population FPR hoặc ngưỡng được chọn lại. Nhánh blur chưa hiệu chuẩn cố ý giữ thang cũ.

Bổ sung mô tả sau khi đọc R34a: tính diện tích background theo cùng distance bands từ GT, để chuẩn hóa FP bằng exposure. Phần lớn FP ở xa có thể phản ánh phần lớn background vốn ở xa; chỉ phần trăm FP thô chưa đủ để kết luận model ưu tiên sai vùng xa. Addendum này không thay model, metric, threshold hoặc primary gate; được ghi riêng là phân tích hậu nghiệm.

Smoketest normal kiểm PCA probe cũ và tính số F64. Hai probe tối ưu riêng kiểm early-stop tại33 và cache F32 host bằng group/loss/gradient/one-update parity rồi đo thời gian; temporary weights bị bỏ. Các tối ưu chưa được bật trong main PCA path, nên không dùng một profile pass để thay numerical supplier giữa lượt.

## Tài nguyên và điều kiện mở public

Account3, tổng cap5,40 USD chia hai sub-envelope: R34a CPU replay/diagnosis0,25 USD và R34b PCA5,15 USD. R34a phải hoàn tất, stopped/0 task và kiểm SHA receipt trước khi R34b mở GPU; không tái dùng reservation. SDK gross mới+cap+reserve2≤25 USD. Preflight120s, replayCPU900s/category trước GPU, smokeGPU300s, fit+normalGPU600s/category, publicGPU900s/category, scoreCPU900s/category; tối đa hai worker mỗi category-stage, không retry. Toàn bộ slot giữ ledger trước từng substage; study cũ đã đóng.

Sau fit numerical/normal gates ở cả hai nhóm mới mở public. PCA anchor normal scale phải replay≤1e−6, public metric≤1e−10, hai normal maps/group phải replay≤1e−5. Chưa có fusion, mask export, production hoặc private upload. Rice M02 gate lịch sử vẫn FAIL.

## Phép kết hợp có điều kiện đã đăng ký trước khi đọc quality R34

Từ giả thuyết representation bổ sung nhau, đăng ký riêng [R35 fixed mean](../configs/experiments/modal/round9-fixed-mean-v1.json), cap mới0,25 USD. Chỉ kích hoạt sau R34b completed quality screen nhưng fail một gate, app stopped và receipts kiểm xong. Candidate duy nhất là `0,5×late48_s4+0,5×group48_s4`, rồi chuẩn hóa bằng validation normal P95, cùng trọng số trên mọi category. Không quét weight, chọn category hoặc dùng GT để hiệu chuẩn.

R35 dùng cache SHA, không GPU/prediction RGB mới; kiểm replay matched controls và anchor trước khi chấp nhận score. Gate so late48 và so anchor giống các mức đã khóa trong protocol; không biến failure R34 thành pass. Đây là thử nghiệm kết hợp thăm dò sau R33 và normal spectrum, không phải xác nhận độc lập. Nếu R34 đã qua mọi gate thì không mở R35 này.

## Kết quả hoàn tất và quyết định

R34a replay đủ18 metric của R33, sai lệch bằng0. R34b hoàn tất cả264 ảnh sau normal gates. Anchor P95 và20 normal map replay đều sai lệch0; không có lỗi worker. R34b **FAIL** vì group PCA làm wallplugs giảm quá guard, dù macro tăng. R35 được kích hoạt đúng điều kiện, **PASS cả primary và anchor gate**. Đây mới là cải thiện thành phần PCA; [R36](39-balanced-fusion.md) kiểm tra tác dụng trong F7.

| Nhánh | sheet_metal AU-PRO@0,05 | wallplugs | Macro |
|---|---:|---:|---:|
| Anchor64, sigma0 | 0,633851 | 0,682830 | 0,658340 |
| Cùng anchor, sigma4, thang cũ | 0,629704 | 0,685561 | 0,657632 |
| Cùng anchor, sigma4, hiệu chuẩn lại | 0,629733 | 0,685566 | 0,657649 |
| Late48, sigma4 | 0,625396 | 0,684355 | 0,654875 |
| Group48, sigma4 | 0,803214 | 0,649801 | 0,726508 |
| R33 pointwise, cache | 0,783667 | 0,654032 | 0,718850 |
| R33 contextual, cache | 0,770881 | 0,605059 | 0,687970 |
| R35 mean50/50, normal calibrated | **0,701246** | **0,707135** | **0,704190** |

R35 so late48: macro+0,049315, từng nhóm+0,075850/+0,022780. So anchor: macro+0,045850, từng nhóm+0,067395/+0,024305; macro regular+0,057542 và shift+0,047029. Không chọn riêng arm thắng từng category. Group PCA và pointwise có macro cao hơn mean nhưng đã fail worst-category; mean đáp ứng tiêu chí cân bằng đã khóa.

![Đối chứng feature, chẩn đoán và thời gian](figures/round9-layer-controls.png)

## Nguyên nhân có bằng chứng và giới hạn diễn giải

1. **Feature supplier giải thích phần lớn gain metal trong các đối chứng này.** Smoothing, hiệu chuẩn lại và48 thay64 chỉ dịch metric nhỏ. Group48 so late48 tăng metal+0,177818, giảm wall−0,034554. Group PCA không dùng decoder vẫn hơn pointwise trên metal; vì vậy chưa thể quy gain R33 cho attention hoặc học reconstruction. Group PCA với pointwise còn khác scoring rule, không phải phép cô lập riêng kiến trúc decoder.
2. **Wallplugs yếu ở shift của feature mới.** Group PCA regular0,810589 hơn anchor0,749594, nhưng shift0,646156 kém anchor0,677044. Ở fixed score≥1 trên normal shift, pixel FPR group29,46% so anchor17,34%, pointwise8,00%. Chênh lệch này gợi ý độ nhạy điều kiện chụp; chưa chứng minh nguyên nhân vật lý cụ thể. Không dùng diagnostic threshold này thay server mask policy.
3. **Decoder bỏ sót tín hiệu lỗi, không chỉ giảm FP.** Wall regular/bad có background pixel FPR gần bằng4,9% ở PCA/pointwise/contextual, nhưng recall GT lần lượt86,16%/74,34%/67,72%. Đây là so sánh tại score≥1 đã chuẩn hóa, không phải recall tại cùng ngưỡng tối ưu hay cùng FPR toàn bộ đường cong. Cần giữ tín hiệu lỗi nhỏ/hiếm trong thiết kế tiếp theo.
4. **Không kết luận FP ưu tiên vùng xa từ khối lượng FP thô.** Wall có99,22% background cách GT>64px, nên98% FP ở xa tự nó không chứng minh lỗi không gian. Sau chia exposure, FPR các band gần GT vẫn cao hơn band xa. Geometry denominator được bổ sung hậu nghiệm và chỉ dùng giải thích, không thay model/gate.
5. **Bottleneck256 là giả thuyết cần ablation riêng.** [Spectrum SHA-verified](studies/modal/round9-spectrum.json) của group features cho rank99 metal696/2235, wall359/1973. Tail energy của centered best affine rank256 lần lượt metal2,43%/9,78%, wall1,32%/8,29%. Output projection256→4096 giới hạn rank trong số thực trước rounding; tail energy là chuẩn MSE trên normal covariance, **không phải** bound cosine loss hay AU-PRO. Cả hai nhóm đều phức tạp hơn256; kết quả không chứng minh tăng width sẽ chữa wallplugs.

## Tối ưu tính toán đã kiểm chứng bằng normal probe

Early-stop ở layer33 cho feature/loss/gradient/một bước AdamW trùng bit hoặc max-abs0 so full teacher. Cache F32 host→CUDA cũng đạt parity0. Median của3 lần đo warmed: teacher metal1,224→1,054s, wall1,454→1,258s, giảm khoảng13–14%. Full teacher+pointwise step metal1,242s/wall1,479s; cache-hit step0,104s/0,102s, khoảng12–14,5 lần nhanh hơn trên probe. Peak18,50GiB.

Đây là một normal original mỗi nhóm, không bao gồm cache fill và chưa đo full48-image training hoặc bộ nhớ của toàn bộ cache. Tối ưu chưa bật trong main PCA path đang cần layer38/39. Có thể dùng kết quả này để chuẩn bị ablation capacity/scoring tiết kiệm GPU, không coi là speedup toàn pipeline đã xác nhận.

## Kiểm toán và bước tiếp

Ước tính worker active: R34a0,016151 USD; R34b1,802780 USD; R35 0,037347 USD; tổng khoảng**1,8563 USD**, không gồm controller/build/startup/storage/egress và không phải hóa đơn. Mỗi app đã stopped/0 task, không có started reservation thiếu receipt. SDK account3 sau đóng hiển thị gross15,19120250 USD; meter có thể cập nhật lại (khác snapshot R35 15,20120250), nên không dùng hiệu hai snapshot để tính phí riêng lượt.

[Validation](studies/modal/round9-validation.json) kiểm24/27/28 source SHA, đúng48 originals, không overlap normal calibration, replay metric/diagnostic/scale/map, geometry denominator, quyết định tái tính và production diff rỗng. [Summary](studies/modal/round9-summary.json) và [account closeout](studies/modal/round9-account-closeout.json) giữ bằng chứng; rice M02 gate lịch sử vẫn FAIL, chưa có cache v6/LR2 để replay đầy đủ.

Ưu tiên tiếp theo: kiểm mean trong F7 trước; nếu không đủ gain, không nới weight sau khi xem score. Sau đó đăng ký một ablation capacity hoặc scoring cùng feature, dùng normal cache/early-stop sau parity trên đủ role, và xác nhận policy toàn cục trên nhóm chưa dùng trước khi mở rộng/private. Không có bằng chứng top100 từ hai nhóm development này.
