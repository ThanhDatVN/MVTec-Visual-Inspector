# Decoder phi tuyến chưa vượt đủ gate

08/12/2026, Asia/Saigon. 264 public originals tái sử dụng, hai nhóm sheet_metal/wallplugs. Replay incumbent chính xác; native storage không mất giá trị.

| Candidate | Utility macro F16 | Delta macro | Worst-category delta | Eligible |
|---|---:|---:|---:|---|
| self_replace | 0.775110706 | -0.001681208 | -0.018802827 | No |
| self_add | 0.778586140 | +0.001794226 | +0.000903426 | No |
| directed_replace | 0.775202502 | -0.001589411 | -0.019391605 | No |
| directed_add | 0.778452278 | +0.001660365 | +0.000017438 | No |

Incumbent ungated hai nhóm:0,776791913. Tất cả bốn candidate fail. Hai additive macro chỉ tăng0,001794/0,001660, dưới gate0,003. Component wallplugs giảm0,210281/0,208480 so global raw. Không mở full-eight hoặc private inference.

Nonlinear self tăng component macro0,006270 so linear self, nhưng metal giảm0,055449 và regular macro giảm0,074162. Nonlinear directed kém linear directed0,128230 macro. Directed vẫn hơn matched nonlinear self; điều này chưa đủ vượt đối chứng mạnh hơn. Fit normal tốt không thay thế phép đo chất lượng trên lỗi thật.

F32/F16 metric error lớn nhất2,25e-5. Các gate số học đều qua; đây là kết quả chất lượng âm. Nhánh binary masks dùng cùng PNG nguồn đã xác nhận. Seed, coefficient, clip, target và threshold giữ nguyên theo protocol đã đăng ký.

GPU query, CPU pack và local265-member readback thành công. App account1 đã dừng, gross meter lúc đóng25,99395448 USD; worker-active estimate0,769010 USD không phải invoice. Public array archive545.566.838 bytes có checksum trong receipt đi kèm.

[Protocol](../docs/30-directed-public-pilot.md), [normal profile](57-directed-mining-normal.md), [candidate metrics](studies/modal/round75-directed-public/local-candidates.json), [closeout](studies/modal/round75-directed-public/closeout.json), [pack readback](studies/modal/round75-directed-public/local-pack-readback.json).
