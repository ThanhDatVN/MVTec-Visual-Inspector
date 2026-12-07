# Family native có đối chứng: chưa có ứng viên đạt đủ gate

08/12/2026, Asia/Saigon.

R66/R68/R70/R71 hoàn tất cùng family tám scorer trên264 public originals của sheet_metal/wallplugs. Đây là development đã dùng nhiều lần. Toàn bộ normal gates đã qua; incumbent replay chính xác, raw H100 metric sai khác tối đa5.81e-06 so nguồn H100 cũ, dưới0,003. Mỗi native storage conversion được xác nhận không mất giá trị. Sai khácF32/F16 tối đa3.27e-05. Không có ứng viên được chọn.

| Scorer | Delta component macro | Component giảm nhiều nhất | Utility macro | Delta utility | Utility giảm nhiều nhất | Đạt pilot |
|---|---:|---:|---:|---:|---:|---|
| raw_expanded | +0.003569 | -0.002561 | 0.776214 | -0.000578 | -0.000604 | Không |
| global_debiased_fixed | +0.000261 | +0.000043 | 0.776828 | +0.000036 | -0.000032 | Không |
| global_debiased_ev99 | +0.003809 | -0.001835 | 0.776253 | -0.000539 | -0.000613 | Không |
| local_raw | -0.022797 | -0.035497 | 0.773680 | -0.003112 | -0.006449 | Không |
| local_debiased | -0.013968 | -0.024220 | 0.776334 | -0.000458 | -0.002804 | Không |
| self | -0.095553 | -0.278270 | 0.774388 | -0.002404 | -0.021633 | Không |
| directed | +0.053693 | -0.016092 | 0.781808 | +0.005016 | -0.012999 | Không |

Incumbent ungated hai nhóm: 0.776791913. Gate component yêu cầu macro≥+0.01, utility≥+0.003; cả hai giữ worst-category≥-0,01 và regular/shift macro không giảm. Những con số này không phải macro của toàn bộ8 nhóm.

Khử nuisance ở cùng rank chỉ tăng component0,000261. Debiased-EV99 tăng0,003809, nhưng raw tăng rank tương ứng đã tăng0,003569; phần hơn đối chứng chỉ0,000240. Vì vậy bằng chứng hiện tại không ủng hộ gán gain EV99 cho debias. Local debiased cải thiện0,008829 so local raw, nhưng vẫn kém global debiased cùng rank0,014229. Một đối chứng con thắng chưa đủ xác nhận toàn phương pháp.

Directed ridge33→17 thắng self17→17 component0,149246 và global raw0,053693 ở macro. Tuy nhiên wallplugs giảm0,016092 component và0,012999 utility; utility wall regular/shift cùng giảm. Dù utility macro tăng0,005016, worst-category safeguard thất bại nên không mở full-eight. Đây là regression chất lượng, khác với các timeout thực thi trước đó.

Proxy synthetic của R65 từng nghiêng về self hơn directed, trong khi public cho thứ tự ngược rõ rệt. Probe trên vài checkerboard không thay thế phép đo chất lượng trên real defects; R74 vì thế báo synthetic riêng và không dùng nó để chọn architecture.

R73 đã đăng ký trước khi mở metrics, chỉ cho phép một supplier qua component/matched gates tham gia phép cộng giữ PCA. Không supplier nào đủ điều kiện, nên nhánh additive dừng trước scoring; không nới gate để thử riêng directed sau khi thấy macro tăng. Bản thử ungated đủ8 nhóm/seed tiếp tục là lựa chọn đã xác nhận.

R74 kiểm riêng decoder mining phi tuyến với cùng48/8/8 normal roles và cùng6,84M parameters cho self/direct. Normal-only pass mới được đăng ký public quality pilot; profile không cấp private eligibility.

R66 wall normal vượt timeout sau fit; R68 dùng lại weights, qua normals và metal public nhưng wall chạm soft deadline. R70 chuyển đúng bundle1,321GB đã SHA-index sang account4. R71 hoàn tất150 wall public trong365,91 giây worker, giữ nguyên mọi numerical/quality gate. CPU pack và scoped local readback kiểm265 members. App đã dừng, meter account4 lúc đóng23,88340592 USD; worker-active estimate0,530892 USD không phải invoice. Các failed envelopes cũ được giữ riêng.

[Protocol](../docs/27-matched-native-ablation.md), [kết quả R71](studies/modal/round71-public-completion/local-candidates.json), [R73](studies/modal/round73-additive-native/result.json), [normal-only R74](../docs/29-directed-mining-normal.md).
