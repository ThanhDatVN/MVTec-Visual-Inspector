# Deployment qualification before the new submission

07 December 2026, Asia/Saigon. This report distinguishes numerical portability
from model selection and private evaluation. The user authorizes continued
execution within USD 30 cumulative usage per owned Modal account.

The selected global seed0 sum/clip10 recipe remains fixed. Its development
macro native-float16 AU-PRO@0.05 is 0.688688; confirmations at seeds1/2 reach
0.687945/0.688030 with every registered all-eight and extension gate passing.
These reused public originals are development data, not a new held-out test.

| Execution path | Evidence | Decision |
|---|---|---|
| Combined H100 PCA | Around 2% map drift; the historical H100 PCA study also failed | Reject; retain original A100-80GB PCA |
| Original A100 PCA | All24 normal originals and all1084 public originals have zero map replay error | Passed component qualification |
| Original H100 seed0 mining | All24 normal originals and all1084 public originals have zero map replay error | Passed component qualification; full private component caching underway |
| Initial classic arithmetic | Native CNN differs under legacy cuDNN settings | Reject; preserve original native-only arithmetic context |
| Separated legacy/native processes | Sheet-metal normal B RMS up to 0.0004295, 28 native F16 ULP, changed fusion gates | R37 fails; do not deploy this path |
| Frozen combined classic loader with native-only proxy | R47: all24 normal B maps are bit equal to the original; all8 warm repeats are bit equal | Normal qualification passes; full public replay required |

The prospective deployment criterion was registered from normal-only evidence:
relative RMS <=1e-5, native float16 difference <=1 ULP, and no normal fusion-gate
changes. The failed historical 1e-7 checks remain recorded. R47's measured errors
are actually zero for all24 originals, including walnuts; this does not establish
the exact cause of earlier container/runtime differences.

All1084 actual public classic predictions must additionally preserve original
strong-mask pixels. The local joint proof uses the actual and original B, plus
the separately public-verified PCA/mining arrays. Canonical native F16 metrics
must replay within1e-10; each actual category and regular/shift scope must stay
within0.003, retain the four prior utility contrasts and original mask counts,
and keep quantization metric error within0.003. The [actual joint proof](49-actual-native-public-replay.md) subsequently passes: macro0.688688427137, canonical metric error0 and maximum actual metric difference7.10e-8; all1084 original strong masks are pixel equal.

The architecture, weights, scalers, tails, mask policy and seed were frozen before
private features. Independently qualified components may cache private inference
while remaining implementation checks run; final fusion/export is still blocked
until the joint proof passes. No private labels, scores or statistics are used
to choose a model or threshold. There is no private quality result and no ready
submission archive yet.

The input inventory contains4090 originals across both private splits. The final
bundle requires8180 native TIFF/PNG outputs, strict finite float16/binary readback,
the unchanged official checker, archive-member SHA readback and final archive SHA.
The user will upload the finished archive manually. Local CPU validation subsequently passed
560 tests, including transport, context restore and strict archive readback checks.

See the [execution plan](../docs/24-research-to-submission.md),
[seed confirmations](47-all-eight-seed-confirmation.md), and
[R47 normal receipts](studies/modal/round47-proxy-normal/result.json).
