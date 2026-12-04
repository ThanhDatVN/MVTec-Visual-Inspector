# Reconstruction có context trên feature nhiều tầng

Ngày04/12/2026, Asia/Saigon. Tiếp theo R30/R31, không kéo dài cấu hình unit-NN đã thất bại. Giữ raw PCA và gói R28 làm đối chứng mạnh; hai nhóm development cũ, không suy ra private rank.

**Đã đóng R32/R33.** Native reconstruction có tín hiệu tốt trên sheet_metal, nhưng global attention kém đối chứng pointwise và hồi quy wallplugs; primary/anchor safeguards đều FAIL. Không mở fusion, chọn model riêng theo category hoặc nâng production. Tổng worker active estimate3,375912 USD; cả hai app stopped/0 task.

## Cơ chế và đối chứng đã khóa trước GPU

Teacher7B đóng băng, H100/BF16/native pad16 như R25. Lấy các block9/17/25/33; target là mean hai nhóm9/17 và25/33. Decoder bottleneck256 có dropout0,2, bốn block rộng256,8 head, hai output4096 theo nhóm đảo thứ tự semantic. Không có skip trực tiếp từ teacher tới output; không trừ CLS hoặc dùng bank unit-NN. Feature teacher dùng `no_grad`, cho phép decoder backward; group grid giữ chữ nhật.

Hai arm có cùng initialization, state keys và số tham số. Arm contextual dùng positive-kernel global attention; pointwise dùng gated Q/K/V tại từng vị trí, không tương tác token khác. Cùng bottleneck, output/loss và optimizer; mixer khác lớp hàm nên đây là đối chứng operator với capacity tính theo số tham số, chưa phải mọi yếu tố tối ưu được cô lập. Dropout seed ghép theo bước. Loss mean cosine của hai group sau flatten toàn ảnh.

[Dinomaly2](https://arxiv.org/html/2510.17611v3) là cơ sở cho noisy bottleneck, attention khuếch tán và reconstruction theo nhóm. [Mã tác giả đã pin](https://github.com/guojiajeremy/Dinomaly2/tree/d03187ac76e167e81d4711dc0c4ae3bb0c8f5c17) được đọc để đối chiếu; implementation compact của dự án có width/layers/backbone/loss khác. Không chạy trainer upstream vốn đánh giá test định kỳ, không suy grid từ sqrt(N), không gọi đây là tái lập bài báo.

## R32: normal-only smoke

[Protocol](../configs/experiments/modal/round8-reconstruction-smoke-v1.json), cap0,60 USD, account3. Một validation-normal probe cố định mỗi nhóm, cùng probes PCA đã chuyển SHA giữa tài khoản. Tối đa một GPU H100/300s, preflight CPU120s, không retry. Ba bước warm và ba bước đo/head; mọi weights tạm đều bỏ. Không dùng smoke weights để khởi tạo lượt train thật.

Kiểm kernel attention bằng normalized dense attention F64; kiểm gradient từ token xa bằng0 ở pointwise và khác0 ở contextual. So PCA probe với anchor cũ, so khớp feature bốn tầng khi yêu cầu bốn đầu ra với khi lấy thêm hai đầu ra PCA. Full-frame forward/backward/optimizer phải hữu hạn, teacher không có gradient và loss normal giảm. Gate peak≤60GiB, paired head step≤2,5s, warm teacher≤2,5s. Đây là numerical/profile gate, không chứng minh tránh tái tạo anomaly.

Chỉ sau smoke mới tính cap train từ runtime. Role dự kiến48 original fit,8 chọn checkpoint,8 audit khóa, tách theo original; validation thật chỉ hiệu chuẩn sau khi khóa weights. PCA anchor cũ dùng cả64 ảnh nên không gọi holdout decoder là holdout độc lập của toàn pipeline. Chưa mở public hoặc cấp reservation train ở thời điểm đăng ký R32.

## Smoke đã hoàn thành và đăng ký R33

R32 **PASS**, app stopped/0 task. Cả hai head có6.838.784 tham số. Teacher warm metal1,232–1,258s, wall1,463–1,470s; ba paired optimizer steps sau warm-up chỉ0,0467–0,0476s và0,0508–0,0509s. Peak17,064GiB; PCA map probes và teacher group ở hai đường chọn đầu ra đều RMS0. Kernel attention so dense error1,82e−16; remote gradient pointwise0, contextual6,76e−7. Sáu optimizer steps tạm/head giảm loss nhưng không đo generalization; các weights này đã bỏ.

[R33 protocol](../configs/experiments/modal/round8-reconstruction-v1.json) khóa500 bước/head, cùng full-frame original draw và dropout seed, regular-only. Chọn checkpoint riêng theo minimum loss normal8 ảnh ở bước100/200/300/400/500;8 audit chỉ mở sau khi lưu SHA weights. Gate selected/initial loss≤0,6, audit loss≤0,6 và prediction spatial std giữ ít nhất5% teacher ở từng group mean, cả hai arm/cả hai category. Những gate này kiểm learning/noncollapse, không chứng minh phát hiện anomaly.

Thời gian `t=maxcategory(max teacher + max paired head)=1,520984408s`. Timeout train tính trước bằng `ceil60(120+500×1,4×t+7×8×t)=1320s/category`; selection groups cache RAM host theo original,48 ảnh RGB train preload, không cache feature public. Train tối đa hai H100, không retry; soft deadline dừng trước hard timeout60s. Normal/public/score timeout600s/category. Cap mới7,60 USD, reservation dự kiến7,411122 USD theo rate SDK; giữ2 USD dự phòng và gross+cap+reserve≤25 USD trên account3. Cap R320,60 USD riêng đã đóng, không tái dùng slot.

Sau fit/audit, chỉ hiệu chuẩn validation nếu cả hai nhóm/arm qua gate. PCA normal P95 cần khớp≤1e−6. Trước public, mỗi head/PCA replay hai normal maps/group≤1e−5. Public chỉ chấm pointwise/contextual/PCA, cùng ID/order R25 và GT native, AU-PRO@0,05. Primary contextual−pointwise macro≥0,01, worst≥−0,01, regular/shift không giảm; đồng thời contextual−PCA macro≥0,015, worst≥−0,02, regular/shift không giảm. Chưa có mask/F1/fusion mới; chỉ khi standalone đạt mới đăng ký phép so F7 phát lại thật. Không chọn category, checkpoint hoặc hệ số theo public.

## Chi phí teacher và cache normal cho đợt sau

Teacher chiếm96,4–96,7% tổng `teacher + paired update` trong profile. [Ước lượng từ tensor thật](studies/modal/round8-normal-cache-sizing.json) cho biết56 original fit+selection cần29,777GiB F32 trên metal và33,469GiB trên wall. Đây chỉ là bytes của hai target groups, chưa gồm allocator/RGB/weights/buffer; chưa chứng minh tổng host RSS vừa64GiB.

Cache normal theo original có thể giảm số lượt teacher cho500 bước từ500 xuống56. Thời gian teacher tương ứng theo profile là629→70s và735→82s/category, **chưa phải speedup thực đo** vì còn truyền CPU/GPU và quản lý cache. Trước khi dùng cho train dài, cần profile đầy đủ RAM/transfer và replay chính xác group, loss, gradient, optimizer update; key phải pin RGB SHA, layer/group transform, checkpoint và backend. Không đổi precision hoặc dùng cache teacher của backend khác. Đây là hướng tối ưu chi phí, không phải kết quả accuracy và chưa có job/reservation riêng.

Lưu bốn raw layer BF16 cũng có cùng số byte với hai group F32, vì teacher gốc đã xuất BF16; cách này giữ thêm khả năng thay grouping mà không lượng tử hóa thêm. Cần replay đúng phép cộng/chia F32 của group trước khi dùng. API timm1.0.30 mặc định `stop_early=False`: R32/R33 chưa bật early-stop, nên các số đo trên vẫn gồm chạy backbone đầy đủ. Bật `stop_early=True` cho train chỉ cần đến33 là một tối ưu riêng cần kiểm tra feature/gradient parity và profile; smoke hiện tại chỉ kiểm đường chọn đầu ra, chưa xác nhận early-stop.

## R33: kết quả học và audit normal

Hai head của mỗi nhóm hoàn tất500 bước, mỗi ảnh fit gốc xuất hiện10 hoặc11 lần, toàn bộ khung hình. Checkpoint theo loss selection đều ở bước500; weights lưu SHA trước khi mở8 audit originals.

| Nhóm | Audit loss pointwise | Audit loss contextual | Spatial std ratio pointwise | Spatial std ratio contextual |
|---|---:|---:|---:|---:|
| sheet_metal | 0,092837 | 0,099387 | 0,646792 | 0,603683 |
| wallplugs | 0,094270 | 0,105342 | 0,696828 | 0,655373 |

Spatial std ratio là minimum của hai group mean qua8 audit originals, dùng unit features. Cả hai arm/cả hai nhóm qua gate learning/noncollapse; đây không chứng minh tránh tái tạo lỗi thật. Peak VRAM16,581/17,055GiB; host RSS quan sát tối đa10,937/11,544GiB với cache8 selection originals. Nạp thêm48 fit groups theo ước lượng bytes sẽ đưa RSS lên khoảng36,461/40,231GiB, **chưa đo total peak khi bật full cache**.

Validation thật có19/33 ảnh normal. P95 pointwise/contextual lần lượt0,145290/0,154925 và0,159912/0,178372. Sáu giá trị PCA normal P95 replay lỗi tương đối0. Chỉ sau khi cả hai nhóm qua calibration, pipeline mới mở public; weight/normal map replay thực hiện trước từng worker public.

## Kết quả public và quyết định

Đã chấm đủ114/150 ảnh. Mười hai giá trị replay normal map (2 ảnh×3 arm×2 nhóm) đều RMS0; PCA public AU-PRO all/regular/shift tái lập chính xác R25. Weights của mỗi nhóm giữ nguyên SHA qua fit, calibration và inference.

| AU-PRO@FPR0,05 | PCA anchor | Pointwise control | Contextual candidate |
|---|---:|---:|---:|
| sheet_metal | 0,633851 | 0,783667 | 0,770881 |
| wallplugs | 0,682830 | 0,654032 | 0,605059 |
| Macro all | 0,658340 | 0,718850 | 0,687970 |
| Macro regular | 0,685900 | 0,731365 | 0,704319 |
| Macro shift | 0,656551 | 0,717545 | 0,687223 |

Contextual−pointwise macro **−0,030880**, metal−0,012786, wall−0,048974; regular/shift cùng giảm. **Primary FAIL.** Contextual hơn PCA macro+0,029630 nhưng wall giảm0,077771, vượt mức giảm tối đa0,02. **Anchor safeguard FAIL.** Không dùng macro dương để bỏ worst-category gate.

Pointwise control hơn PCA macro **+0,060509**, chủ yếu từ metal **+0,149816**; wall vẫn **−0,028798**. Đây là quan sát mô tả trên arm đối chứng, không biến thành một primary win sau khi thấy public. Nếu đối chiếu cùng ngưỡng worst−0,02, arm này cũng chưa đủ điều kiện mở rộng. Không chọn pointwise riêng cho metal và PCA riêng cho wall dựa trên chính bảng này.

Thí nghiệm cô lập operator contextual/pointwise trên cùng input, initialization, số tham số, draw ảnh, dropout và lịch train. Nó không cô lập được đóng góp của feature9/17/25/33 so với PCA anchor38/39, số ảnh fit48 so với64, hoặc scoring cosine so với PCA residual. Vì vậy chưa thể quy gain metal hoàn toàn cho decoder. Cũng chưa có bằng chứng về SegF1/ClassF1, sáu category khác, private hoặc top100.

[Kết quả gốc](studies/modal/round8-reconstruction/result.json), [summary](studies/modal/round8-summary.json), [audit kiểm chứng](studies/modal/round8-validation.json).

![Learning, locked audit và quality](figures/round8-context-reconstruction.png)

## Kiểm chứng và chi phí cuối

| Study | Cap USD | Reservation giữ trong ledger USD | Worker active estimate USD |
|---|---:|---:|---:|
| R32 normal engineering smoke | 0,60 | 0,475782 | 0,063927 |
| R33 paired training/calibration/public | 7,60 | 7,411122 | 3,311985 |

Tổng worker active estimate **3,375912 USD**. Đủ11 worker attempt receipt, không runtime failure, slot chưa chạy hoặc started reservation thiếu receipt. Train thực tế719,774/822,499s trong timeout1320s; public232,683/370,121s trong600s. Gate chất lượng FAIL khác với lỗi thực thi. Estimate không gồm controller/startup/build/storage/egress, không phải hóa đơn; cap/reservation không đồng nghĩa chi phí đã dùng.

[Account3 closeout](studies/modal/round8-account-closeout.json) ghi0 active MVI task; cả hai owned app stopped. Gross workspace cộng dồn13,431112 USD, vẫn giữ reserve2 USD dưới main cap25 USD. Meter có thể trễ/điều chỉnh, không lấy chênh lệch snapshot làm chi phí riêng study. Các ledger/exposure cũ vẫn giữ nguyên.

Source checks17/17 ở R32 và20/20 ở R33 PASS. [Validator](../scripts/validate_round8.py) kiểm lại roles48/8/8, exposure10/11, lựa chọn minimum loss, audit sau khóa, SHA weights, IDs/order, PCA replay và hai quyết định. Fixture CUDA attention/gradient, full-frame optimizer, normal map replay đều qua; Ruff, JSON/SVG parse qua, PNG đã xem. [Local checks](studies/modal/round8-local-checks.json) ghi6 license-guard test PASS; không chạy Torch local. Production/recipe/baseline không đổi so `d1d0b76`; rice M02 gate vẫn FAIL, không private submission.

## Phép thử tiếp theo cần cô lập feature supplier

Giữ cấu hình R28 và raw PCA. Dừng việc thêm global attention cho cấu hình này; pointwise là đối chứng nghiên cứu có tín hiệu tốt, chưa là model thắng gate toàn cục.

Ưu tiên tiếp theo là một **đối chứng PCA trên cùng feature và cùng48 ảnh**, trước khi tăng depth, train lâu hoặc ghép theo category:

1. Giữ anchor PCA38/39/64 ảnh/sigma0 đã replay. Thêm PCA38/39/48 ảnh/sigma4 làm control cùng dữ liệu và smoothing với decoder.
2. Fit PCA trên hai group9/17 và25/33, đúng48 ảnh fit của R33, cùng EV0,99/F64 và sigma4. So với control ở bước1 để tách tác dụng feature supplier khỏi số ảnh/smoothing.
3. So group-PCA với pointwise R33 đã khóa. Đây là quality comparison giữa scorer; cosine reconstruction và PCA residual vẫn khác, cần báo giới hạn đó. Chỉ hiệu chuẩn bằng normal và không chọn rank/layer theo public.
4. Trước fit lớn, kiểm cache normal F32 hoặc raw BF16 và early-stop bằng feature/loss/gradient/update replay. Chọn budget từ profile mới; không giả định cache là speedup đã đo.
5. Khóa tất cả nhánh/gate trước một lượt development score. Tiếp tục dùng safeguards worst-category/regular/shift; không chọn riêng metal sau public. Chỉ mở fusion/F7 phát lại hoặc tám nhóm khi toàn bộ điều kiện đã đăng ký đạt.

Kế hoạch này **chưa chạy/cấp reservation**. Nó nhắm vào yếu tố chưa được cô lập sau gain metal và hồi quy wall; không khẳng định rằng PCA nhiều tầng sẽ tốt hơn trước khi kiểm chứng.
