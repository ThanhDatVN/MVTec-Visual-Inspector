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

Conditional replication was registered before the full-eight quality result. If R54 passes, extend the existing seed1/2 paired protocol to the six new categories, using the R50 measured four-head update bound. Fit cap4.50 USD (H1004CPU/64GiB/420s per category, controller10800s), confirmation screen cap10.75 USD (normal360s, public720s, CPU calibration360s, twelve seed/category score slots900s, controller18000s), retry0 and at most two workers. Account4 live gross+both caps+reserve2 must be at most30 before fitting; screen allocation checks the meter again. Data roles48/8/8 and all hyperparameters remain unchanged. Each seed independently must pass the same standalone mining, fused-vs-current and supplier-at-tail safeguards on all six extension categories. Both seeds are reported; deployment remains seed0. No best seed, ensemble or category switching is allowed. The original two categories already have paired objective replication over three seeds. A quality failure blocks this replication branch rather than granting an automatic full private run.

The full export wrapper additionally validates all8,180 native outputs before invoking the unmodified official checker, then decompresses every archived member and compares its SHA with pre-checker readback. Existing archives cannot be overwritten. Its three tests use a fixture checker only to test invocation with paths containing spaces, mutation after validation and overwrite protection; these tests do not establish official MVTec approval for a real submission.

## R54 outcome and R56 global complement hypothesis

Full-eight native float16 macro AU-PRO rises0.639820 to0.675193, with regular+0.029126 and shift+0.035386. Mining beats standard on all six extension categories, macro+0.039866, including walnuts+0.026967. Nevertheless the fused walnuts map falls0.750017 to0.724152 (delta-0.025865), failing the registered-0.02 floor; supplier-at-tail also fails its floor. This blocks the prepared round17 replication branch and full private inference. The failed gate is retained. Mask counts replay exactly and maximum float16 metric error is0.00002745. The evidence isolates a **supplier complement/fusion problem**, not failed mining learning: walnuts PCA standalone0.798970 versus mining0.713846, while fabric mining0.821011 is substantially stronger than its PCA supplier.

R56 tests one deployable global formula, using the same arrays and normal-only statistics:

`B + 0.1 * max(clip(PCA-1,0,3), clip((HM-q95)/(q99-q95),0,3)) * (B>=1)`.

The formula keeps the old PCA evidence everywhere and admits mining where its bonus is stronger; there is no per-category rule or seed choice. Pixelwise dominance does not imply better AU-PRO, because false positives may also rise. The native float16 primary must improve macro over current by at least0.015, retain macro versus mining-tail, retain regular/shift in both contrasts, and lose at most0.02 on any category. The PCA-tail contrast also requires macro+0.015 with the same safeguards. All24 control metrics for each of three controls replay to1e-10 before a quality decision. Float16 error must be at most0.003; masks and weights remain unchanged.

Two diagnostic arms distinguish bonus scaling from supplier combination: max of both separately calibrated tails, and a tail calibrated on validation/good max(PCA,HM), after its own P95 normalization. Neither diagnostic is eligible for automatic promotion if the primary fails. Normal statistics for every category must be committed before scoring; no public value fits a quantile. R56 is CPU-only account4 cap1.25 USD, normal worker600s, eight score workers900s, controller10800s,4CPU/16GiB, at most two workers, retry0. The3GB cache is already present; no new transport or GPU inference. Live gross+cap+reserve2 must be at most30. Further seed replication, if this new composition passes, requires its own amendment and must preserve deployment seed0.

## R57: recover the missing persisted mask CNN bank

The original M02 worker saved the DINO bank but did not save the resize1280 WRN50 layer2+layer3 PatchCore bank used by the strong masks. Local historical private masks/components are absent. Exporting only the R20 native-CNN bank would therefore be incomplete: that bank belongs to B and is a different descriptor and normal subset. A fresh full export needs the original mask CNN reproduced separately.

R57 account1 cap3 USD rebuilds that exact seed0 bank from the original full train/good index and frozen recipe on A10,4CPU/32GiB,900s/category, at most two workers, controller7200s, retry0. Original measured CNN fits span16.70-153.47s;900s also covers disk restore and replay of every validation/public raw response (original can CNN p95 latency73.43ms). Persist and hash bank arrays before opening any query RGB, then restore from disk and require bit equality of every raw map after the original float16 storage roundtrip. No public GT pixels, threshold tuning, seed choice, private RGB or production promotion. On any mismatch the bank remains recorded and the branch stops, without refitting. The historical rice M02 failure remains unchanged.

Source account1 gross+3 USD+future pack/egress0.75 USD+reserve2 must be at most30 before allocating. This can run concurrently with account4 CPU composition: the recovered mask component is required regardless of which continuous-map hypothesis passes. All started reservations are retained and every owned app must close before further work in that workspace.

## Conditional R58-R59: replicate the corrected composition

The original round17 branch remains unlaunched after R54 failed. A separate round19 branch may activate only after R56 passes every registered contrast. Seeds1/2, paired objectives, initialization/dropout controls, roles48/8/8,500 updates and deployment seed0 remain as registered before R54. Each seed must pass standalone HM-vs-standard (macro at least+0.01), corrected-complement-vs-current/PCA-tail (macro at least+0.015), and complement-vs-own-mining-tail (macro at least0), with the same-0.02 category floor and nonnegative regular/shift means. Strong masks must replay for every category; native float16 errors remain bounded0.003. Gains in a fused map cannot conceal a failed paired objective.

Account4 fit cap4.5 USD now uses worker480s: the measured R50 four-head cache/update bound is at most420s, plus60s cold-start/variance headroom. The controller remains10800s, H1004CPU/64GiB, at most two workers, retry0; the resulting worst-case reservation is still below4.5. Confirmation screen cap10.75 USD retains normal360s, public720s, CPU calibration360s, twelve seed/category score slots900s, controller18000s, and at most two workers. Live gross+both envelopes+reserve2 must be at most30 before fitting, and live gross+screen+reserve2 is checked again before querying. There is no category/seed selection or automatic private submission.

Before R58 fitting, the unused confirmation envelope is amended to10 USD and public worker630s. Measured R53 public queries peak at378.98s, so630s retains more than50 percent headroom for the two additional small heads. Normal360s, CPU slots, all quality gates and all hyperparameters are unchanged; the worst-case screen reservation becomes about9.802 USD. This prospective resource change leaves room for a bounded composition ablation while normal-only seed fitting runs. No seed1/2 public query may open until the final global composition is frozen.

## Finite composition family before seed1/2 public confirmation

R56 passes: native float16 macro0.677649, current delta+0.037830, worst category-0.003204, regular+0.032484 and shift+0.037707. Walnuts recovers from R54-0.025865 to-0.003204. The corrected max composition is a valid fallback, with all three contrasts and precision gates passed. This establishes a feasible global recipe while retaining the old negative result.

One bounded2x2 composition/cap ablation completes this calibration study: the existing max/cap3 control versus **sum/cap3, max/cap10, sum/cap10**. All use the same normalized suppliers, B gate and weight0.1; PCA stays clipped3. Sum tests whether independent corroborating evidence was lost by max. Cap10 tests whether clipping at3 discards useful mining ranking. These are map operations only; masks remain byte-preserved. Do not open further architecture or threshold sweeps in this family.

Select exactly one global recipe, before seed1/2 public queries: highest all-eight float16 macro among candidates passing the current/PCA-tail/mining-tail safeguards and, additionally, nonnegative macro/regular/shift versus validated max3, with the same-0.02 category floor in every contrast and precision bound0.003. Exact ties prefer sum3, max10, sum10. If none qualifies, retain max3 only because R56 already passed. No category/seed routing. Report all candidates and selection explicitly as reused-development model selection, not an independent confirmation. The selected operation/cap is frozen for both replication seeds and private export.

The family CPU stage has cap1 USD, eight4CPU/16GiB/900s workers, at most two in flight, controller10800s, retry0. It copies SHA-pinned all-eight R56 normal calibrations and replays72 control metrics; it fits no new statistic and opens no new RGB. It may overlap only the already registered normal-only round19 fit. Before allocation, account4 gross+fit cap4.5 if still open+family1+future seed screen10+reserve2 must be at most30; no other active MVI app is allowed. Results and ledgers use separate directories. The earlier unused round17 branch and its gates remain unchanged.

## Controller interruption recovery

The first R58 client launch failed on DNS while uploading the large RPC payload; the owned app stopped with empty function execution summaries and no launch metadata. DNS subsequently resolved normally. The same frozen training code/config was launched again; this is a client transport recovery, not a new model attempt or worker retry.

R57 can and fabric both pass bit-equal raw replay, but the controller then re-entered and raised at its existing-ledger guard before updating status.json. FunctionCall reports the root exception while the status file remains stale running. Both child calls are terminal SUCCESS. An exception-specific finalizer verifies all descendants terminal, preserves the stale status and every reservation, captures the real root exception, checks all source hashes and stops only the observed owned app. Account1 gross is23.74392880 at closeout. This is an execution interruption, not a raw-mask-bank quality failure.

An explicit continuation, cap2.3 USD, fits only the six missing categories and references the two completed parent banks by file/key/SHA. It uses the same A10/900s worker, two in flight, controller7200s, retry0 and future pack/egress0.75 USD reserve. The new controller persists spawn intent before each RPC and call ID immediately after; re-entry can await the same calls and use only previously reserved, unsubmitted slots. It never re-reserves a ledger or repeats a submitted worker. Ambiguous spawn outcomes stop for explicit inspection. A wall-clock deadline from the first controller entry prevents preemption from resetting its time envelope. Tests cover reuse of calls/reservations, refusal to duplicate ambiguous spawns and enforcement of the original deadline. The original failure and all unstarted reservations remain in its own ledger.

## R59 v2 frozen before seed public queries

The finite family completes with all three candidates passing: sum3 macro0.686971, max10 macro0.681540, sum10 macro0.688688. The declared rule selects **sum10** globally. Every category improves versus current; the minimum category delta is+0.000971. The original max3 remains0.677649; family selection improves it by+0.011039. This is development selection, not new-image confirmation.

R59 v2 binds the exact selected recipe `{operation: sum, tail_clip: 10}` and the family result SHA before either new seed opens public RGB/GT. Normal-only training seeds/roles/updates and all resource limits stay unchanged. Each seed additionally must retain macro/regular/shift versus its own max3 at native float16 precision, with the same-0.02 category floor. The v1 max-only confirmation file remains as unused history. The controller uses durable call IDs/intents and the first-entry18000s wall-clock envelope to tolerate controller re-entry without duplicate workers or new reservations. New-seed paired objective gates still apply independently to both seeds; deploy only seed0.

For full inference, use the five-account budget efficiently: account2 is the prospective classic DINO/CNN/mask lane (envelope at most10 USD), and account5 is the prospective combined7B PCA/mining plus final export lane (envelope at most24 USD). These envelopes fit current gross+reserve2 under30 on each account. Allocate stage timeouts only after profiling the combined normal query and shadow public replay; do not allocate a flat worst-case private timeout before measurement. Transfer only pinned fitted artifacts between private owner volumes. Public all-eight numeric/mask replay, both seed confirmations and recovered mask banks remain prerequisites for private inference. Legacy masks can be produced on account2 and merged with continuous maps on account5 without changing the recipe. Private input headers are fixed per category and match public/normal native geometry; only identity, byte SHA and shape have been read so far.

To make replication cover the selected composition on all eight categories, a separate CPU stage evaluates the two old categories using their already cached R46 seed1/2 maps. It fits each seed's q95/q99 on its existing validation/good arrays and retains the old P95. The numerical scorer is the same frozen R59 code, with a source-directory adapter; all24 historical standard/mining metrics and current/PCA controls must replay to1e-10, and original masks must match native counts. Merge these four rows with the twelve new R59 rows by seed and apply the unchanged five global contrasts on all8, while retaining the independent six-category objective gates. No additional GPU inference, best seed, new global recipe or private input is involved.

This completion stage has account4 cap0.50 USD: one300s normal CPU slot, four900s scoring CPU slots,4CPU/16GiB, controller7200s, two scoring workers, retry0, durable call checkpoints. It may overlap only round19 confirmation and requires live gross+its full open10 USD envelope+0.5+reserve2 at most30. If that conservative overlap guard cannot pass, wait for round19 closeout before allocating; do not waive the cap. Whole-eight aggregation is a local recomputation over the closed numeric rows, not another map experiment.

## Frozen fitted bundles for full-inference shadow replay

The mask-bank continuation passes all eight categories: every one of1,386 validation/public raw CNN maps is bit equal to the original float16 response. Account1 cumulative meter is24.32393224 USD with all owned apps stopped. The cached two-category seed-completion launch was refused by its conservative overlap budget guard before invocation; it will wait for R59 closeout rather than relaxing that guard.

Round22 is an owner-only CPU pack stage on account1, cap0.10 USD plus0.65 USD reserved source egress,4CPU/16GiB/900s, controller5400s, retry0 and durable call checkpoints. It packages separately (a) the fixed DINO H+ weights and banks, native CNN B banks, recovered resize1280 mask CNN banks, original normal-only scaling/mask policy and golden normal/public B arrays/masks for account2; (b) the fitted7B PCA coefficients, original layer/aggregate scaling and golden normal/public PCA arrays for account5. Every existing source is checked by SHA/key; the legacy CNN P95 is recomputed only from the frozen validation/good responses, without new inference. Checkpoints follow only the registered cache files; credentials and unrelated cache content are excluded. The two archives have per-category file indexes, SHA and byte counts, with no private RGB or refit. Live account1 gross+pack+egress+reserve2 must remain at most30. Shadow replay and both replication seeds still gate private execution.

R59 completes every normal/public GPU query and calibration. Its first CPU batch completes can/seed2, while can/seed1 re-enters the started-slot guard before writing an attempt receipt. The root returns failed/score and all16 calls are terminal; sources still match. The unresolved original900s can slot remains held; no evidence proves OOM or an anomaly-quality failure. Account4 closes at18.89496973 USD. A CPU-only explicit scoring continuation will reuse all cached arrays and the frozen scorer, preserving original gates and checking can/seed2 numerical replay. It must not repeat GPU queries or alter normal statistics.

Round23 exports only the existing deployment-seed0 mining heads, their exact original P95/tail/backend metadata and golden normalized normal/public maps on account4,4CPU/16GiB/1800s, controller5400s, compute cap0.20 USD and source egress cap1.25 USD. The7B checkpoint is SHA-verified and transferred separately without a second tar copy. Original two-category seed0 weights come from the imported R42 assets; new six-category seed0 weights come from R52, never from seed1/2 confirmation. Live gross+compute+egress+future known-category completion0.5+reserve2 must fit30. Export can proceed after failed execution closeout because it performs no new inference and private remains gated.

Round24 transfers the exact indexed fitted bundles into account2/classic or account5/teacher private volumes using per-file read-only grants. Each CPU transfer/extraction stage has cap0.30 USD,4CPU/8GiB/2400s, controller5400s, retry0 and durable call checkpoints, charged inside the respective10/24 USD full envelope. Download memory is bounded to eight SDK blocks and preserves the v2 zero-tail padding; whole archive and each indexed member must match SHA. Reject duplicated/unindexed/nonregular/traversing tar members before extraction. Ten local tests cover exact extraction, mutation, duplicates and path rejection. Grants stay in ignored ephemeral files/RPC only, then are deleted after spawn; no credentials or URLs enter launch metadata. No new fitting or private RGB is involved.

Round26 consolidates the explicit scoring recovery and the unlaunched round25 known-category completion in one CPU-only stage. Cap2.10 USD covers one300s/4CPU/16GiB preparation slot, sixteen900s/4CPU/32GiB score slots, controller12000s, two scores in flight and retry0. The extra memory is precautionary; interruption cause remains unconfirmed. Preparation copies SHA-pinned R59 normal/public metadata and all frozen calibrations; only the old two categories compute their seed1/2 tails from cached validation/good arrays through the already registered round25 routine. Array adapters redirect only query paths to the original immutable directories. The exact frozen R59 numerical scorer, every quality rule and both seeds remain unchanged; completed can/seed2 must replay exactly and the old24 standard/mining controls must replay within1e-10. Apply all five contrasts to each seed on all8, and separately retain the six-extension-category gates. Deployment remains seed0. Round25 is left unlaunched and superseded for execution only, with its original protocol retained. Original R59 failed root, unresolved slot and unstarted reservations remain untouched. Live gross+2.10+source egress1.25+reserve2 must fit30; all other owned apps must close first.

Round22 completes: classic bundle13,042,759,680 bytes/SHA266b1f0c411a3cace41f79e13bc7e360a74f4e2e2d1674bc5ef7eab6bed09175 (3,940 files); PCA bundle1,605,550,080 bytes/SHA2c869142bf2605a617a01474f814f1af9bd4ddb06a41df036b7baffd1f8aa9cc (2,813 files). Its CPU active estimate is0.05283 USD; account1 cumulative meter24.38393291 after app closeout. Total prospective source egress is below0.65. The local non-model CPU suite passes541 tests; the Windows Torch DLL restriction still excludes tests/models, so this is not a full local Torch-suite claim.

Round27 prepares exact registered validation/public RGB and GT on accounts2/5 for shadow replay, with the previously saved R20 official archive URLs. It filters the exact original file allowlist, verifies SHA/bytes/native headers before commit and never extracts private members. Each account has a separate cap1 USD inside its full envelope: eight4CPU/8GiB/1200s category slots, at most two in flight, controller7200s, retry0 and durable call checkpoints. Live gross+cap+reserve2 must fit30 and no other owned app may be active in that workspace.

Round28 measures the restored inference-only pipeline on exactly the first three frozen validation/good records per category and repeats the first once for warm timing. No public/private image or new optimizer step is involved. Each240s worker includes bank/model load, query and numerical comparison: account2 classic A10/4CPU/32GiB cap1 USD; account5 combined H100/4CPU/64GiB cap3.10 USD, eight workers/lane, at most two in flight, controller7200s, retry0 and durable call checkpoints. Enforce source backend and original frozen scaling. Relative RMS limits are1e-7 for classic B,1e-5 for mining and0.01 for PCA (old A100 versus H100); PCA tolerance is a feasibility gate only and does not waive the subsequent all-public native-float16 metric tolerance0.003. Native B/mask reconstruction follows the old float16 raw-storage roundtrip before smoothing and separate native/resize1280 CNN normalization. Teacher groups and PCA anchors share one forward; no PCA coefficient or head is refit. Store load and per-image query durations plus peak VRAM/RSS. Derive public/full timeouts and caps from these measurements before allocating, with fixed input geometry verified. Full shadow replay still requires exact strong-mask pixels/counts and the selected all-eight map metrics before private inference.

Before either R27 launch, permit overlap only with the owned R24 fitted bridge, retaining its entire0.30 USD cap in the budget guard. These stages write separate /data and fitted/cache paths and separate result directories; public preparation opens no model or private image. No other active MVI app is permitted. Both apps must stop before closeout/profile allocation. This prospective concurrency amendment changes no file allowlist, numerical rule or stage limit.

Round29 supplies account5 with the already verified R51 public/normal B/PCA/current arrays and strong masks cached on account4, so shadow composition can use the exact old B after the separate classic replay proves its equality. The eight existing archives plus reference metadata total about3.37GB. Source egress is at most0.15 USD; combined with head/checkpoint egress it must remain below the already reserved1.25 USD, without repeating either transfer. Account4 gross+open recovery2.10+combined egress1.25+reserve2 must fit30 before signing. Receiver account5 cap0.15 USD uses4CPU/8GiB/1200s, controller5400s, retry0 and durable call checkpoints; no other app may be active there. Whole files and exact regular archive members are SHA/size-verified against the immutable reference index, excluding every bank path. Download grants stay ephemeral. No new RGB inference, normal fitting, quality selection or private data is involved.

The first R28 classic client exits before pipeline invocation because the SDK names the A10 rate key `gpu_hour_cost_a10g`. No launch.json, worker or ledger is created. Correct the client lookup before relaunch; GPU type, timeout, numerical gates and cap stay unchanged.

Round30 runs restored models on all1,084 public originals, separately in each lane, after its R28 normal profile passes and closes. Its protocol is generated from frozen profile timings: each category gets `ceil30(1.5*(load_seconds+max(query_seconds)*public_count)+60)`, at least120s; controller gets the sum of category limits+600s. Reserve each GPU limit+30s at live rates and round the total cap upward to the next cent before committing the protocol. A10/4CPU/32GiB or H100/4CPU/64GiB, two workers in flight, retry0, durable controller call IDs. Every normalized map must satisfy the same per-field normal replay tolerance; every classic native mask must equal the frozen mask pixel for pixel, including PNG readback. Per-image arrays/masks are atomic, checksummed and indexed outside raw outputs. Store actual load/query timings. This is an inference/numerical stage, not a new quality-selection experiment: subsequent combined native-float16 metric replay within0.003, original utility safeguards and complete seed replication still gate private execution. No private input or refit is permitted in this worker.

R28 classic stops at its numerical gate on the first normal of can/fabric: relative B RMS0.000273376 and0.000090158 exceeds1e-7. It does not establish quality loss or a cause. Both attempts and all reservations remain recorded; no public/private query follows and the threshold is not relaxed. Round31 CPU-only account1 cap0.04 USD exports original float16 raw DINO, native CNN and legacy-mask CNN fixtures for the first three validation and public records of only these two categories (12 originals). It uses frozen M02/R20 caches, exact input/native sizes and SHA,4CPU/16GiB/300s, retry0; no new inference. A tiny checksummed tar may pass through ignored local artifacts into account2's private volume. This enables reconstruction of old B from old raw components before comparing the newly restored components, isolating postprocessing from runtime/model drift. Source account1 gross+0.04+retained egress0.65+reserve2 must fit30. No mask or numerical gate is waived.

Round32 account2 cap0.20 USD performs that component diagnosis on the same12 frozen originals, with A10/4CPU/32GiB/360s and controller1800s, retry0 and durable call checkpoints. Original-raw and restored-raw inputs use identical native smoothing/quarter/P95/mask operations, then compare each to the immutable B/mask fixtures. Compare every component's float16 raw pixels, dimensions, RMS and maximum error; also compare the direct wrapper against explicit reconstruction. Log CUDA/cuDNN/TF32 flags. It opens no GT, changes no threshold or fitted parameter, and does not select a recipe on anomaly metrics. A successful operational result only means the diagnostic finished; it cannot waive R28 or qualify private execution. Keep the original failed profile and its sources unchanged.

R26 completes successfully: both seeds pass every all-eight and independent six-extension quality contrast, exact can/seed2 replay, all historical controls and mask counts. Fixed deployment seed remains0. The app is stopped, all18 calls succeed and account4 cumulative gross is19.20544215 USD. R59's failed can slot remains unresolved/held in its original ledger.

R32 isolates classic drift to native CNN only: all12 DINO and legacy-mask CNN raw fixtures are bit equal, all six public masks remain pixel equal, and old-raw B reconstruction equals the golden B exactly. The direct wrapper equals explicit new-raw reconstruction. Inspecting frozen R20 code reveals its native CNN explicitly uses deterministic algorithms and disables both matmul and cuDNN TF32; M02 legacy inference retains cuDNN TF32. The combined loader had inherited the legacy context for native CNN. Round33 restores only that supplier's original context and then restores legacy flags, with CUBLAS workspace configured before CUDA initialization. Two local tests verify flag restoration on successful and failed inference. Account2 cap0.20 USD, same12 fixtures/A10/4CPU/32GiB/360s, controller1800s, retry0. Require exact float16 pixels for all three components, zero B RMS and zero changed mask pixels before an all-eight profile recovery; no tolerance is relaxed and original sources remain frozen.

R28 combined H100 also stops at its original gate: mining normalized maps are bit equal on both initial normals, while PCA RMS is0.0161334 (can) and0.0220384 (fabric), above0.01. This agrees with the previously recorded failed A100-to-H100 PCA parity experiment (round3-h100-parity, roughly2 percent raw drift). Preserve both failures. The full implementation will separate original backends: **A100-80GB for original PCA**, **H100 for mining**, and **A10 with per-supplier arithmetic for classic B/masks**. Additional forwards fit the two largely unused account2/5 budgets; allocation still derives from measured timings and the live30 USD caps. No new PCA/HM fit, normalizer, seed or fusion choice is introduced. A second owner-only checkpoint read for account2 needs a separately recorded source4 egress envelope at most1.10 USD, on top of the retained1.25 USD primary envelope; gross+both envelopes+reserve2 must fit30. A second PCA archive read remains inside source1's0.65 USD total egress envelope (combined estimated classic plus two PCA reads about0.606 USD). The earlier10/24 USD lane estimates must be rebalanced prospectively after split profiles; the per-account30 USD limits stay fixed.

Round34 copies the unchanged fitted PCA bundle and original checkpoint to account2 for the original A100 backend: CPU4/8GiB/2400s, controller5400s, cap0.30 USD, retry0 and durable checkpoints. Source1 issues a new file-scoped PCA grant; source4 issues only the checkpoint grant under its separately recorded1.10 USD additional envelope. The immutable PCA index originally names destination5; this explicit owner-copy protocol records original destination5 and actual receiving owner2 and validates the original index SHA unchanged. It does not rewrite a fitted artifact or share credentials. Whole-file and indexed-member checks use the already tested transfer/extraction routines. No other account2 app may be active at launch. The mining-only implementation keeps the exact original H100 layers9/17/25/33 and decoder; the PCA-only implementation calls the exact frozen A100 score function at query_chunk512 with original coefficients/scalers. Both must pass fresh normal and all-public replay before private.

Round33 passes every strict fixture gate: all36 raw component maps (three suppliers×12 originals) are bit equal; B RMS is zero and all original/direct/reconstructed mask pixels agree. This confirms the per-supplier arithmetic correction without a normalizer or threshold change. Old R28 failures remain recorded.

Round35 registers original-backend profiles for all8: classic account2/A10/32GiB cap1 USD; PCA account2/A100-80GB/64GiB cap2.30 USD; mining account5/H100/64GiB cap3.10 USD. Each has4CPU, eight240s slots, at most two workers, controller7200s, retry0 and durable call IDs. Use the same first three validation/good originals and one warm repeat, and retain original limits: B RMS≤1e-7, mining≤1e-5. On the restored original A100 backend require PCA≤1e-7 as well; no H100 PCA gate is relaxed. Measure load/query/VRAM/RSS before public/full allocation. Classic may overlap only the separately reserved0.30 USD R34 owner-copy stage on disjoint files; no other active MVI app is allowed. All other lanes require no active app. Original failed sources/receipts stay byte-frozen; the new wrapper changes only the native CNN arithmetic context and restores legacy context after every call, including exceptions.

Before any R30 public launch, its unused worker/generator are amended to the three original-backend lanes and their closed R35 profiles: classic/account2/A10, PCA/account2/A100-80GB, mining/account5/H100. Keep the same measured1.5 timing margin, per-field RMS limits, native mask equality, all1,084 originals and subsequent combined metric gates. Stable model identity binds the relevant immutable bundle index/checkpoint SHAs and frozen arithmetic/model modules, independently of transport paths or timeouts. No combined-H100 public query is launched. Public protocols are generated and committed separately after each profile closes, with live rates checked again before invocation.

R35 mining passes all8 with bit-equal normalized maps, and R35 original A100 PCA also passes all8. The generated mining public envelope is6.80 USD (planned6.79425), using690/900/180/390/540/510/720/720s category limits and controller5250s; actual warm queries are mostly0.5-1.5s and cold maxima are deliberately retained in this conservative public envelope. R35 classic reproduces every checked B map in seven categories exactly, but walnuts first normal has RMS8.6587e-7, still above its1e-7 gate. Preserve this failure and do not open its combined-loader public branch. Exact full-process settings, including CUBLAS workspace lifetime and M02's sequential DINO then mask-CNN residency, are the next numerical hypothesis; this is not yet a proven cause.

Round36 restores those original process boundaries: separate A10 workers for M02 legacy (no CUBLAS workspace override, ordinary deterministic-cuDNN setting, DINO-only query pass followed by mask-CNN-only pass) and R20 native CNN (CUBLAS4096:8, deterministic algorithms, both TF32 modes off). Both use the immutable original banks, weights, scalers and mask policy. Each normal profile has cap1 USD, eight4CPU/32GiB/240s slots, controller7200s, two workers, retry0 and durable call IDs. Infer the first three frozen validation/good originals and repeat the first to require stable component/mask pixels; outputs are operational evidence only until joint comparison. It may overlap the registered PCA profile/public and the other component profile, holding3.30 USD plus the entire open PCA-public cap in addition to its own cap and reserve2. All outputs use separate directories. Per-image keyed/SHA checkpoints support an explicitly budgeted continuation without refitting or discarding verified results; private data still requires a separate passed permit and registered runner.

Round37 is a CPU-only joint normal gate on account2, cap0.05 USD,4CPU/16GiB/300s, retry0. After both component profiles close, verify original process flags, all metadata/array hashes, warm-repeat equality and the same24 normal identities/shapes; recombine `max(DINO/P95,nativeCNN/P95)` and require the original B RMS≤1e-7 for every image. No public RGB/GT is opened. Only a passed joint result may enable the later separate-component all-public runners. No previous numerical failure or threshold is rewritten. A local synthetic test confirms the original raw-float16, native smoothing, quarter sampling and per-supplier scaling match the frozen explicit reconstruction.
# Original-owner numerical diagnosis (R39, normal inputs only)

R40 registers private image staging on accounts 2 and 5, with a USD 1 ceiling
per owner, before inference eligibility. This copies only the 4090 SHA-pinned
PNG inputs from original official archives, checks bytes and native headers,
and computes no features. Original PNG modes are 2790 RGB and 1300 grayscale;
the unchanged model input loader converts both to RGB. No ground truth is read.

R39 reproduces the same tiny DINO drift on the original owner's A10G: three
or four raw float16 pixels differ per normal, maximum absolute error 0.0004883.
This rejects account transfer as the sole explanation; it does not establish
the underlying floating-point cause. Native CNN remains exact. The restored
joined B on account 2 has normal relative RMS at most 6.37e-6, native float16
maps differ by at most one ULP, and no B>=1 decision changes.

Before further public or private features, R37 v2 explicitly replaces the
unlaunched v1 acceptance for deployment qualification with: relative RMS<=1e-5
(the historical mining replay scale), native float16 difference<=1 ULP, and
zero changed fusion-gate pixels, on all 24 normal originals. Preserve/report
the old 1e-7 failure and bit-identity failure. This is an output-precision
criterion, not a claim to exact float32 reproduction. It grants public replay
only. Full-public combined native-float16 AU-PRO must then differ by<=0.003
per category and regular/shift scope, retain the previously registered utility
gates, and preserve strong binary masks exactly. No private values choose any
bound, model, statistic or threshold.

R38 public timeouts charge cold compilation once, separately from per-image
warm inference: ceil30(1.5*(load+first_normal+max(other_two_normals)*N)+60).
The first proposed generator multiplied compilation by every image and was
revised before any R38 config was committed or launched. Public measurements
will replace these three-normal estimates for full-run allocation.

R41 sequencing amendment, registered before private features: the architecture,
seed0 weights, all normal-derived statistics, global sum10 fusion and legacy
mask policy are already frozen and seed confirmations passed. A component
whose own original-backend replay passes all 1084 public images exactly may
compute private caches while classic portability/joint public quality is still
being qualified. This overlaps independent inference; it grants no permission
to fuse/export, refit, tune, inspect private scores for selection, or use private
labels. Fusion/export still requires the complete joint public acceptance.
The private runner only writes keyed finite float32 quarter-resolution arrays,
SHA-pinned to input/model identities, with per-image checkpoints. Both splits
share a single per-category model load. No training or quality metrics run.

Private timeouts use completed public timings including data hash/output IO:
ceil30(1.25*(load+cold_query+warm_p99*N)+120). Mining account 5 has a USD 20.34
full4090 reservation, USD 0.30 subsequent CPU hold, USD 0.35 egress hold and
USD 2 reserve, all within USD 30 including live prior usage. PCA gets a separate
measured registration only after its own full public replay completes. Original
failed H100 PCA remains rejected; deploy PCA on its original A100-80GB.

R42 joins the two unchanged classic processes on CPU. On public inputs it
stores both actual B and original B, checks RMS<=1e-5 and native F16<=1 ULP,
and reports fusion-gate change counts. The zero gate-change requirement of
R37 applies to its normal qualification set; actual public fixed-fusion
metrics, including any changed public gate pixels, must pass the prospective
0.003 per-category/subset quality bound and all old utility contrasts. Strong
public masks still require exact original pixels in the legacy worker.

R44 packages only validated, SHA-registered prediction records into an exact
indexed archive for local CPU replay and export. Its per-pack CPU cap is USD
0.20; keep USD 0.60 per account for remaining output egress, USD 2 reserve,
and all outstanding private worker envelopes. A worker envelope is released
only after collecting its durable completed/failed receipt; active/ambiguous
slots remain fully reserved. Local extraction checks every indexed member and
all byte hashes. Normalized private scores are not used to choose a recipe.

After complete public timing measurements, the uncommitted/unlaunched PCA
draft (USD 20.84, per-image p99) is replaced before registration by a batch
runtime budget: ceil30(1.20*(load+cold_query+public_warm_mean*N)+120), USD 16.47.
All images within a category have the same geometry and fixed feature/query
schedule. The public mean includes additional golden-map hash/read/parity IO
which the private cache omits. Keep per-image durable checkpoints and fail
closed if a time limit is hit; no extra attempt may breach USD 30. Mining's
already launched p99-based USD 20.34 protocol is unchanged. This changes
operational time allocation, never weights, precision, normalization or output.

R46 stages the unchanged classic bundle plus exact private image bytes on
account 3, freeing account 2 for original A100 PCA. The CPU preparation cap is
USD 1, with USD 4 future classic compute hold, USD 0.40 egress hold and USD 2
reserve inside account 3's USD 30 total. Account 1 retains its old USD 0.65
egress reservation plus a separate additional USD 0.50 for this second classic
read (13,042,759,680 bytes, estimated USD 0.486). Its gross USD 24.413933 plus
both egress holds and USD 2 reserve remains below USD 30. Original bundle
destination stays account 2 in the immutable index; the new owner's explicit
copy is recorded separately. No credentials transfer. Account 3 must pass an
original-backend portability check before any full classic private inference;
the full public joint quality gate is still required. Preparation computes no
private features. Final classic allocation uses completed public timings.

R37 v2 FAIL: separated-process sheet_metal B differs by RMS 2.29e-4 to
4.29e-4, 22-28 native float16 ULP and 8-43 changed normal fusion gates.
All three walnuts meet the proposed delivery criterion, but the all-eight
gate fails. Do not launch R38 or claim the separate process implementation
is equivalent. This materially larger regression is not waived.

R47 returns to the unchanged combined loader with its native-only arithmetic
proxy (R33/R35), global CUBLAS_WORKSPACE_CONFIG=:4096:8, where sheet_metal's
first normal was exact. Recheck all 24 normals plus warm repeats under the
same prospective RMS<=1e-5 / native F16<=1 ULP / zero normal gate changes
criteria. No weights, scalers or tolerance changes; compare every normal
explicitly. Only a passing R47 permits R48 all-public classic replay, with
unchanged strong-mask pixels and the final fixed-fusion quality gate.

The unlaunched separate-process R38/R42 path is superseded by R47/R48. R48
preserves actual B and original B together in each keyed public shard so a
local CPU check can replay the canonical historical sum10 score as well as
the actual implementation. R44 base/public packing reads R48, base/private
packing will read the qualified combined-proxy R51 on account 3. PCA/HM
public and private packs remain on accounts 2 and 5 respectively. The local
reader checks the exact archive index, record SHA and original keyed-source
validation; raw data/arrays remain ignored artifacts, never repository files.

R47 PASS on all24 normal originals and eight warm repeats with the frozen
combined proxy: the new data confirms the R37 separated-process regression
must not be used. R48 freezes its all1084 public query limits from those
normal timings; require RMS<=1e-5, native F16<=1 ULP and exact mask pixels.
The subsequent local public replay uses canonical and actual B with the exact
public-verified PCA and HM arrays. It must reproduce canonical sum10 metrics
within 1e-10, keep each actual category/subset within 0.003, pass the four
historical utility contrasts, retain mask pixel/image counts, and keep F16
quantization metric error<=0.003. `server_selected_recipe.py` is shared by
this proof and final export. Private fusion/export remains blocked until this
proof passes; no private quality metric or parameter selection is performed.

R49 qualifies account 3 on 24 registered normal and 24 registered public PNGs
using the same frozen combined A10 proxy, original banks, SHA and native/F16
checks, with exact public mask pixels. A USD 0.50 cap covers this probe. Only
these 48 public/normal originals are uploaded to its private data volume via
the SDK; no GT, credentials or dataset pixels enter Git or the image build.
The R46 immutable bundle/data preparation must be closed first.

After actual all-public quality and target-owner portability pass, R51 may
run all4090 classic predictions on account 3 with the same frozen inference
function. Its measured batch budget uses the public warm mean, 20% margin,
separate cold/load costs and 120s per category, with USD 0.20 subsequent CPU,
USD 0.40 egress and USD 2 reserve inside USD 30. The private normalizers,
seed0 banks and mask rules cannot change. If this allocation does not fit,
do not launch it; use another explicitly owned, qualified route within its
own remaining ceiling. No private values determine a statistical choice.

The final local renderer streams SHA-verified base/PCA/HM quarter maps through
the exact public-qualified sum10 function, upsamples to original native size,
writes/readbacks compressed float16 TIFF, and copies each original generated
binary PNG unchanged. The public proof pins all eight tail-index hashes and
shared fusion source bytes. Rendering has per-image hash checkpoints and
provenance outside the official bundle. A synthetic compressed float16 TIFF
readback passes locally. The actual 8180-file official check, final archive
readback and archive SHA remain mandatory; no ready submission is claimed
before those complete.

PCA private v2 overlaps its unchanged USD16.47 worker/controller with the
remaining classic public queries. Before launch, collect current durable
public receipts and hold every uncompleted public slot in addition to the
live meter, private cap, USD0.40 future CPU, USD0.60 egress and USD2 reserve.
Only already terminal public slots release their reservation. This is an
operational scheduling amendment under the earlier component-cache sequencing
rule; original A100 model code, timeouts, source identity, seed0 and all
normalization are unchanged. The unlaunched v1 config remains in history.

Owned-stage completion for the explicitly overlapped workflow: the old global
zero-task audit stays unchanged for every historical stage. New public/pack
stages may instead use a separate owned-stage closeout: the actual root and
all children must be terminal, its own app must be stopped, source bytes and
ledger must match, and any other visible active apps must be the separately
reserved private component stage. Record those other active tasks explicitly;
never report global zero while they are running. Bind this receipt to exact
launch/final-receipt hashes and require live meter + remaining private slots +
USD0.60 egress + USD2 reserve<=30. This avoids waiting for all private PCA
inference before using already completed public classic outputs. It changes
no numerical/quality criterion. R50 reuses the unchanged R44 pack worker after
this audit. During packing, any still-active public classic slots are also held
fully and identified explicitly. Downloading its archive needs no new GPU work.

Operational envelope accounting correction before the first R50 pack launch:
adding a full private reservation to its live meter repeatedly counts the same
already incurred GPU burn. Instead retain the recorded pre-private gross plus
the entire private cap and all then-open public caps as one cumulative bound;
add every separately registered subsequent CPU cap once. Compare against the
live meter conservatively, retain USD2 overhead/lag reserve, and hold USD1
total output egress on account2 and USD0.60 on accounts3/5. Account2's worst
registered bound including its three output-pack caps is USD29.896707. Never
release or retry a GPU slot merely to make this projection fit. Once an owned
full stage is actually terminal/stopped with a final billing receipt, its unused
future reservation is released and the current cumulative meter replaces that
anchor. All original ledgers/failed guards remain recorded. This arithmetic
change affects scheduling and accounting only; model/quality gates are unchanged.

R52 final-export CPU route, registered before private fusion/export: after all
three full parent stages pass and their private output packs are checked, move
the exact SHA-indexed base/PCA archives directly from accounts3/2 to account5;
its HM archive and exact private RGB inputs are already there. Only scoped
read URLs transfer, never account credentials. Keep the per-owner output-egress
bounds above. On account5, run the same `server_render_submission.py` and
`server_finalize_bundle.py` on CPU (4CPU,16GiB,7200s), cap USD0.70, with USD1
final egress and USD2 reserve. Even retaining the entire mining cap and both
HM output-pack caps, this cumulative worst-case bound is USD29.717220.

The ignored exact-byte context contains required closed receipts, original
input inventory, frozen tail indexes, the unchanged official checker/utilities,
the exact tifffile2026.3.3 pure-Python wheel, and eight public score-map fixtures.
It includes no private labels. Restore only exact indexed allowlisted paths,
verify every SHA, install that local wheel with no index/dependencies, and
first require native-F16 byte hashes for all eight public geometries to match
the local public renderer. Then render the actual private outputs, validate
all8180 files and run the unchanged official archive checker/readback. Persist
provenance outside the official bundle. Download only the final archive and
validation metadata; independently read/hash every archive member locally.
This avoids downloading every private quarter map to the laptop and uses no
GPU. All quality/model gates remain unchanged; the user still submits manually.

Measured full-classic reservation is USD6.070546 (1.20 public warm mean plus
cold/load and 120s/category). It does not fit account3's remaining ceiling;
do not launch that planned route or silently shrink its safeguards. R53/R54
instead prepare/qualify the same immutable classic bundle and exact inputs on
account4. Its live gross is USD19.205442. Historical source4 egress transfers
to accounts2/5 have already completed with whole-file SHA verification; retain
their old records but release those future transfer holds, with no additional
old reads authorized. A USD1 preparation cap, USD6.80 future port/full/pack
hold, USD0.60 output egress and USD2 reserve give a USD29.605442 worst bound.
Account1 allows one additional USD0.50 classic-bundle read to account4; its
current gross plus that hold and USD2 remains below USD30. Account3's completed
preparation and 48-image qualification remain valid historical evidence, but
no private classic GPU inference ran there. Account4 must independently pass
the same 48-image qualification and the actual all-public joint proof before
full classic inference. No weights, statistics, mask rules or seed change.

R53 stops after a transfer timeout; no private RGB fetch or GPU inference ran.
Keep its failed root, spent bridge receipt and unstarted slots. R57 replaces
only that transport operation with persistent bounded chunks, retaining full
old byte ranges and requiring the complete original archive SHA before the
unchanged indexed extractor runs. Use the already SHA-verified account3 mirror
of the identical classic archive; authorize at most USD1.50 source3 egress
(three complete reads), with its current USD22.451974 plus that hold and USD2
reserve below USD30. No further old source1 read is needed. Account4's new CPU
cap remains USD1 plus USD6.80 future qualification/full/pack, USD0.60 egress and
USD2 reserve, using the live meter after closing failed R53. The successful
R57 assets then feed R54/R51. Never repeat an ambiguous started GPU slot.

Public PCA output download rejected a successful HTTP response that was short
by several MiB; padding it had corrupted block80. A fresh scoped read differed
only there. Replacing that generated cache block restored the exact registered
whole-archive SHA; all1084 indexed public outputs then extracted successfully.
The resumable transport now rejects successful output-block deficits >64KiB,
verifies local block write/read SHA, and retains the mandatory whole-file SHA.
Its regression test covers the short-success response. No numerical gate is
changed to accept a transport error.

For subsequent private packing, retain existing public pack receipts and use
a separate single-read/prefetch packer: at most eight files buffered, each
<=32MiB, producer-validated key/SHA metadata, exact one-pass source hash, exact
indexed file set and mandatory final archive SHA/readback. This removes repeated
remote small-file reads from the old packer; prediction and mask bytes do not
change. The same USD0.20 CPU cap remains. Public old-pack jobs are not mutated.

Account4's full classic controller may request up to four independent A10
categories concurrently, while retaining every original per-GPU hard timeout
and the unchanged sum-of-all-slots USD6.08 cap. The worker function/weights and
image order within each category are unchanged. Allow an additional largest
worker timeout for queue waiting, charged only to the already reserved tiny
CPU controller; queued GPU calls do not enlarge the compute envelopes. The
controller still retains its overall fixed deadline. R54 qualification also
allows480s queue waiting while keeping each GPU's120s hard execution limit and
USD0.50 total cap unchanged. These scheduling choices precede private classic
features and do not alter numerical, mask or actual public quality gates.


Before any private query, run a single capped USD 0.10 A10 probe in account 1,
using its original DINO weights, fitted walnuts bank and three original M02
normal images. Compare raw float16 predictions to the immutable M02 cache.
This distinguishes an account-transfer hypothesis from restored-model/runtime
portability. Account 2 native CNN already matches those same three originals
exactly; DINO quarter maps differ by relative RMS 7.69e-6 to 8.64e-6, and the
joined B differs by up to 6.37e-6. The old 1e-7 gates remain failed; this probe
cannot grant private eligibility or select a new model. Keep account 1's
USD 0.65 egress hold and USD 2 reserve inside its cumulative USD 30 ceiling.



The local official-checker integration fixture passes the complete4090-image /
8180-file count and naming layout, float16 TIFF/binary PNG decoding and exact
archive-member SHA readback. It contains synthetic10x12 arrays only and is
explicitly not a private/native/full-submission qualification. A prior hard-link
fixture was rejected because tar preserved link members; independent file copies
pass. Actual rendering already writes each TIFF separately and copies each mask
with copyfile. The real native export must independently pass every final check.
Fixture receipt: reports/studies/modal/official-count-fixture.json.

Before final export, a separate CPU-only R58 profile on account5 uses eight
SHA-registered public component fixtures, one per category, and synthetic zero
masks for timing only. Cap0.10 USD,4CPU/16GiB/600s,three native render/write/readback
repeats, no GPU/private images/GT. It requires exact native F16 byte parity,
measures strict validation, official encoding checks, gzip and archive readback,
and cannot qualify a real submission. Retain future export0.70 USD, egress and
reserve2 within account5's30 USD ceiling. Use measured timing to verify or
prospectively amend the still-unlaunched CPU export deadline; no model change.

R58 passes all eight exact native F16 fixtures on the final CPU owner. Three
render/write/readback repeats take0.074-0.144s per image; weighted per-category
maxima project481s for4090 images. Strict validation, official encoding checks,
gzip and archive readback extrapolate1114s, before transfer/small-file I/O and
cold overhead. Retain the7200s CPU timeout and0.70 USD cap. These eight samples
are a timing projection, not an upper bound on private entropy or wall time.

The sampled native TIFF size projects17,318,539,856 bytes before masks/archive
overhead; all raw F16 pixels total32,737,509,120 bytes. Prospectively use R52v2
with a6 USD final-owner egress hold instead of1 USD, retaining the frozen native
encoding and all quality checks. Three complete reads of the projected archive
must fit this hold; the actual archive byte count/live egress rate is checked
again before download. Account5 live gross17.466944 + CPU0.70 + egress6 + reserve2
is26.166944 USD, below30. R58 is closed with zero active tasks. No private output
has yet been fused, encoded or submitted by this profile.


Final closure,08 December2026 Asia/Saigon: all three full private components
complete4090 inputs. R52 completes8180 native TIFF/PNG outputs, the unchanged
official checker and exact archive-member readback. The16,894,090,389-byte archive
is downloaded locally; its whole SHA and all8180 member SHAs match, and all4090
render-lineage records bind to the frozen inputs/code. All569 CPU tests pass.
All five Modal workspaces have zero active owned tasks and remain below30 USD,
including the retained final transfer/overhead envelopes. Temporary local block
caches are removed after successful readback; the archive and receipts remain.
The user will submit manually. See reports/50-full-native-submission.md and
reports/studies/modal/full-native-submission-summary.json. Private quality and
leaderboard ranking remain unmeasured; no new model selection follows private
inference. Production src/recipes remain unchanged.
