# Từ R48 tới xác nhận đủ tám nhóm và bản nộp mới

Ngày 06/12/2026, Asia/Saigon. Người dùng yêu cầu nghiên cứu thêm, phân tích kinh nghiệm và, sau khi đủ thử nghiệm/chốt kỹ thuật, chạy full rồi chuẩn bị gói để người dùng tự nộp web. Chỉ chuẩn bị gói; không tự upload hoặc dùng điểm private để chọn lại mô hình. Yêu cầu mới cho phép chuẩn bị bản nộp tiếp theo; giới hạn hai lượt trong charter là lịch sử của nghiên cứu trước, không cấm công việc mới này. Giữ nguyên mọi kết quả/gate lịch sử.

## Kết luận từ các thử nghiệm đã có

1. **Representation, objective và calibration có tác dụng khác nhau.** Mean/hard-mining tăng qua ba seed, routing thêm không đủ ích lợi. Mapping current làm F7 giảm, tail mapping đã khóa đưa macro0,703441→0,754847. PCA-tail gần như không tăng, nên đây là tương tác supplier/mapping, không phải cứ tăng boost là tốt.
2. **Normal loss/FPR thấp không bảo đảm giữ được lỗi.** Aligned L2, residual distribution, robust image centering và nhiều normal models đều qua numerical/normal checks nhưng fail anomaly gates. Không lặp lại chọn score-only từ cùng public.
3. **Nhiều nguồn hơn hoặc ảnh lớn hơn không tự tạo gain.** Native CNN, local subspace, adapter và fusion đã có regression theo category/shift. Cần paired controls và worst-category gate trước full private.
4. **Map và mask cần chứng minh riêng.** Gain mining kèm normal-shift pixel FPR tăng; image empty-mask gate đã làm mất recall. Mặt nạ v6/v5 cũ mạnh hơn mask của nhiều head mới. Không dùng AU-PRO để tuyên bố SegF1/ClassF1.
5. **Hai nhóm development không đủ chốt.** R48 mới đo264 originals; sáu nhóm còn lại đã dùng trong các nghiên cứu AD2 khác. Cần đủ1084 public originals, giữ macro theo category, báo regular/shift và paired object uncertainty, không gọi là held-out toàn dự án.

## Các hướng khác còn có cơ sở

| Hướng | Cơ sở ngoài và kinh nghiệm nội bộ | Quyết định ở vòng này |
|---|---|---|
| Mining + normal-tail, giữ retrieval B | R42/R46/R48 có paired/seed/replay bằng chứng trực tiếp | Ưu tiên mở rộng đủ8; giữ fraction80%, easy gradient0,1,500 steps, seed0, q95/q99, weight0,1/clip3/B≥1 |
| Khử positional subspace trước local PCA | [DPLM-AD](https://arxiv.org/html/2611.35541v1) dùng semantic-free probes để tách hướng vị trí, khác R27 local PCA trực tiếp đã fail. Tác giả báo AD/VisA và các tập bổ sung, không có bằng chứng AD2@0,05 đủ cho dự án | Giả thuyết dự phòng; cần probe normal/synthetic trên đúng native7B rồi matched global/local/debiased ablation. Không chép rank32 từ ViT-L sang7B hoặc gọi là đã sửa R27 |
| Dự đoán cross-layer bất đối xứng | [Fault-guided prediction](https://arxiv.org/html/2611.08140v1) chỉ ra target-depth sensitivity và copying shortcut; kết quả chính là AD/VisA/Real-IAD, pixel localization còn yếu hơn Dinomaly2 | Nếu full8 còn điểm yếu, đo normal/synthetic layer response trước chọn source/target, giữ cùng capacity/budget. Chưa có AD2 gain; không thay decoder hiện tại ngay |
| Re-encode ROI ở2x | [HiFRA-AD](https://www.mdpi.com/2073-8994/18/11/1922) chọn4 vùng và cộng residual; số AD2 dùng@0,30, không so trực tiếp@0,05 | Dự phòng cho lỗi sub-token, đặc biệt can. Cần4-crop1x/2x cùng context/budget và coverage/FP safeguards; không lấy GT chọn ROI |
| Full-frame image/mask calibration | Bài học image gate cũ, native normal-shift FPR và mask erosion failure | Chỉ mở với normals ngoài fit mọi supplier và synthetic theo original; khóa recall/SegF1/ClassF1 safeguards. Trước mắt ưu tiên khôi phục mask baseline mạnh, không mở threshold sweep public |

[Dinomaly](https://arxiv.org/html/2405.14325v5#S3.SS4) là cơ sở giảm gradient token dễ, không bằng chứng chuyển sang AD2. Các liên kết trên đã đọc lại ngày06/12. Không có nghiên cứu nào thay thế kiểm chứng full-frame/native, shift và binary mask của dự án.

## R49–R50: chuẩn bị và profile trước cấp training

Account4 có checkpoint7B pinned từ R44. Upload vào private volume của chính workspace này các file public đã có ở máy:64 training normals, toàn validation/public và GT public của sáu category theo thứ tự **can→fabric→fruit_jelly→rice→vial→walnuts**. Không private RGB ở stage này, không credentials, không blob feature thô. Metadata/shard SHA kiểm trước dùng. Teacher backend H100 chính xác và checkpoint/RoPE giống R42/R46.

R49 CPU warm cap **0,50 USD**: xác minh archive/từng member/checkpoint26,864GB và extract public-only. Worker1200s; controller1800s; retry0. Hash/readback trước GPU, không decode public. Upload chỉ bytes trong manifest local đã có và không ghi data lên Git.

R50 normal-only profile cap **4 USD**:6 worker H1004CPU/64GiB/360s, tối đa2 đồng thời, controller7200s; retry0. Local PIL headers cho cache56 dự kiến15,313–33,469GiB; đây là dự phóng, chưa phải full-cache measurement. Profile dùng56 fit/selection, loại audit/validation/public; đo F32 bit/stride/hash, exact standard-control loss/gradient/one-update parity, RSS≤56GiB, VRAM≤60GiB, four-head cache step≤1s. Temporary weights không dùng làm initialization training. Roles là64 normal IDs R20 chia48/8/8, giống chính sách R33.

Đọc rates/gross mới trước mỗi stage, giữ reserve2/main cap25 của account4. Timeout+30s/slot phải nằm trong cap và mọi slot giữ trước spawn. Không có retry tự động; lỗi phải có receipt và không xóa reservation. Giữ envelopes dự kiến cho fit≤4,50 USD và screen≤8,50 USD, nhưng chỉ cấp contract timeout từ profile thực đo sau khi R50 pass. Tổng dự kiến warm/profile/fit/screen17,50 USD; nếu gross+envelopes+reserve vượt25 thì dừng cấp mới, không âm thầm tăng cap.

## Xác nhận và điều kiện chốt

Sau profile, đăng ký paired mean_std/mean_hm seed0 cho sáu nhóm,6,84M parameters/500 steps, cùng initialization/sampler/dropout và normal-only selection. Audit mở sau weights đã lưu/hash. Giữ checkpoint hai nhóm đã xác minh R42, không train lại/chọn seed mới. Normal calibration phải qua trên cả8 trước public; replay seed0 ở hai nhóm và F7 controls trước chấm candidate mới.

Primary toàn8 là F7 mining-tail đã khóa từ R48. So F7 PCA-current: macro AU-PRO≥+0,015, worst category≥−0,02, regular/shift macro không giảm. Báo riêng sáu nhóm mở rộng và hai nhóm đã biết; không dùng hai nhóm cũ che regression. Trên sáu nhóm, mean_hm so paired standard cần macro≥+0,01, worst≥−0,02, regular/shift không giảm. So supplier PCA-tail để không quy calibration chung thành lợi ích mining. Không chọn expert theo category hay best seed sau public. Object bootstrap chỉ mô tả uncertainty trên development đã dùng lại.

Mask cho bản nộp là nhánh độc lập: ưu tiên khôi phục M02/v5-style mask đạt public SegF10,6094, thay vì mặc định mask nativeB0,5204. Chỉ đóng băng sau kiểm đủ8, F1/FPR/recall và byte/metric replay. Nếu không khôi phục được cache v6/LR2, ghi rõ baseline mới; không gọi approximate recipe là v6. Giữ rice M02 gate FAIL. Nếu một gate quality fail thì dừng nhánh đó và ghi negative result; không phát hành gói chỉ vì đã trả tiền chạy.

## Full private và gói người dùng tự nộp

Chỉ sau public full8 và mask/replay/numerical gates, commit recipe/artifact hashes/calibration và chạy inference4090 private RGB, không fit lại hoặc chỉnh theo private distribution. Có thể tách GPU7B/CNN/DINO và CPU fusion/mask/export để dùng cache xác minh. Account5 dự kiến cap≤20 USD, chỉ cấp timeout dựa profile thực đo; reserve2/main cap25. Nếu chi phí bound không vừa thì tối ưu đúng số học/reuse artifacts trước, không bỏ category hoặc split.

Đối chiếu [trang dataset chính thức](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2) và code utils tải từ trang đó; dùng checker chính thức làm chuẩn cuối cho cấu trúc archive, không suy từ một GitHub wrapper. Native map float16 TIFF, mask PNG0/255, cùng ID/shape, đủ8 category và hai split. Kiểm finite/overflow, decode-readback, counts, missing/duplicate/extra IDs, ZIP traversal, manifest/SHA256, khả năng resume và disk budget. Khác biệt quantization phải báo. Không tạo archive thiếu mask rồi gọi là bản nộp hoàn chỉnh.

Đầu ra: archive đã qua checker, SHA256, export provenance, bảng public và hướng dẫn ngắn để người dùng upload trên benchmark.mvtec.com. Không tự submit/login hoặc viết lên server; không dùng private score làm vòng tuning mới. Nếu điều kiện chưa đủ, báo chính xác gate chưa đạt và giữ gói ở trạng thái chưa sẵn sàng.

## R51: khôi phục đối chứng và artifact trước full

Account1 chỉ chạy CPU export cache đã đóng, cap0,15 USD, worker900s/controller2400s/retry0; egress envelope riêng tối đa0,20 USD chỉ dùng khi biết số byte thực. Gross+hai cap+reserve2 phải≤25. Giữ đúng R20 B/PCA/F7 arrays và M02/v5-style control masks của R19, export kèm banks DINO/nativeCNN, normalization và provenance để kiểm chứng/chuẩn bị export. Kiểm SHA/key/ID/order/native, current formula byte equality và mask checkpoint hash; không inference GPU, fit, threshold sweep hoặc private input. Egress ước tính theo live rate và byte count phải nằm trong envelope trước download; không lấy max envelope làm phí đã phát sinh. Việc sao chép artifact sang account4/5 là owner-to-owner private volumes, không công khai dataset/weights. Bước này có thể chạy song song với upload/profile vì không chọn thêm model theo public.

R51 lần đầu dừng sau239,35s CPU vì cache mask bốn nhóm R2 chưa có category-complete marker (phiên bản cũ chỉ có global result). Lượt lỗi/ledger/source được giữ, app phải đóng trước recovery. Recovery riêng cap0,10 USD, không thay cap/ledger lần lỗi: đọc global result theo identity đã pin, tái tạo mask từ đúng raw M02 components/ngưỡng/rule đã đóng băng và yêu cầu byte equality với từng PNG cũ trước export. Tận dụng shard đã qua SHA ở directory cũ với nguyên policy key, không đổi weights, threshold hoặc GT. Worst-case mới0,088635 USD phải nằm trong cap mới; account gross+0,10+egress0,20+reserve2≤25. Nếu không khớp mask thì dừng, không tái fit/tune để buộc khớp.

Trước khi launch R49, bulk upload6,46GB bị treo và remote path chưa được tạo; tiến trình task-owned được dừng, không có worker/reservation R49. Transport amendment chuyển sang CPU range-fetch từ các official archive URL đã lưu, qua cùng public_files/extract_public guards và đúng1.979 SHA file. Hai category fetch đồng thời,8 ranges/category, cap/timeout/data roles/quality gates giữ nguyên. Không private member được extract. Local tar/manifest được giữ để kiểm toán; không coi upload chưa xong là dữ liệu remote đã sẵn sàng.

Đối chứng công khai được đóng tar theo category trên source CPU (cap0,04 USD), không đưa banks vào lượt chuyển này. Sau đó dùng temporary read-only grants cho đúng các archive có SHA để bridge trực tiếp vào private volume account4, cap CPU0,15 USD. Grant URL chỉ ở file artifacts tạm/RPC riêng, không ở Git, launch metadata hoặc log; token tài khoản không chuyển. Zero padding của Modal Volume v2 block download giữ đúng implementation SDK đã đọc và toàn file phải qua SHA trước commit. Bỏ đường vòng uplink máy cá nhân, giữ nguyên byte/map/mask và ledger các lần lỗi. Account4 gross+fit4,50+screen9,25+bridge0,15+reserve2 phải≤25.

Phân bổ screen dự kiến điều chỉnh trước execution từ8,50 thành9,25 USD: normal worker300s bao gồm teacher và hai lần native histogram/P95/tail; public630s, CPU calibration360s/replay400s/score900s, controller18000s, retry0. Tổng slot dự kiến khoảng9,05 USD theo rates hiện tại, không thay quality gates. Primary dùng đúng native float16 TIFF precision; thêm guard sai số AU-PRO F16/F32≤0,003 trên từng category/subset. Binary mask phải giữ pixel/image counts y hệt đối chứng M02 mạnh. Không dùng gain hai nhóm cũ để bù gate mining-vs-standard trên sáu nhóm mới; không chọn best seed/category theo public.

The first scoped bridge failed with HTTP403 after0.40s, before archive transfer. Its app, source and ledger remain closed and preserved. A local request to the same grant returned403 with urllib and200 with the SDK HTTP client. Recovery has a separate0.15 USD cap and uses the SDK aiohttp/TLS behavior with the same zero padding and whole-file SHA, retry0. R53 transport parent was amended before any public scoring. Grants are refreshed before launch and omitted from logs.

Frozen launch metadata now contains1-2 MiB of public file manifests and normal-cache hashes. The pre-commit size exception is restricted to round16 launch.json files, capped at4 MiB; the512 KiB limit remains for other files, and the dataset-image/history license guard is unchanged.

## 07/12: CPU scoring recovery and explicit account budget

The user explicitly authorizes continued experiments within **30 USD per Modal account**. Future registrations may use main cap30 with2 USD retained for delayed billing/storage/overhead; no old cap, reservation or failed gate is rewritten. Check live cumulative meters plus every prospective envelope before allocating workers, and retain reservations for entries without completion receipts.

R53 completed all six new normal and public GPU queries, all-eight normal calibration, and both historical category replays. Fabric scoring completed. The can scoring call returned AssertionError before its attempt receipt was persisted, with a start marker already present; its initial interruption cause is unconfirmed. All pinned sources still match. The whole original can slot remains unresolved/held, the app is stopped, and account4 cumulative gross at closeout is11.29355441 USD. Missing quality evidence is not treated as a failed anomaly model.

R54 is an explicit CPU-only recovery capped at1 USD: eight score slots4CPU/16GiB/900s, controller0.125CPU/0.5GiB/7200s, at most two workers, retry0. All GPU query, calibration and replay metadata are SHA-pinned from R53. The original scoring function and all seven arms/quality rules remain byte-frozen. A small adapter reads six-category query arrays from the parent directory while writing recovery results separately. Fabric must replay exactly. The failed parent, its unresolved start and ledger remain untouched. No GPU inference, new weights, threshold changes or public-based expert selection. Positive-pixel storage bounds were inspected before allocating the recovery; no evidence currently establishes OOM as the interruption cause.
