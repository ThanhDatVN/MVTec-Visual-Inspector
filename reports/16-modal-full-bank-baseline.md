# Full-bank Modal component reproduction

Date: 2026-12-02; stage M02a.

Status: **numeric_gate_failed**. Evaluated 8/8 categories.

Protocol: `configs/experiments/modal/baseline-v1.yaml`, frozen in commit `1d45db3`.
The CPU data-transport amendment was committed in `3614531`; model settings and input bytes are unchanged.
A10, tile batch 2, seed 0; full train normals, validation normals and test_public.
All dataset contents match the M00 frozen manifest. Private splits are excluded.

The AD 2 public tests have already been used for development; this is not a new held-out evaluation.

| Category | Component | Reference AU-PRO | Current AU-PRO | Delta | Reference SegF1 | Current SegF1 | Delta | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---|
| can | tiled_knn | 0.000741 | 0.000725 | -0.000016 | 0.000000 | 0.000000 | +0.000000 | True |
| can | patchcore | 0.144983 | 0.146986 | +0.002003 | 0.001218 | 0.001330 | +0.000113 | True |
| fabric | tiled_knn | 0.414210 | 0.414101 | -0.000109 | 0.408038 | 0.410247 | +0.002209 | True |
| fabric | patchcore | 0.524826 | 0.524826 | +0.000000 | 0.060436 | 0.060436 | -0.000000 | True |
| fruit_jelly | tiled_knn | 0.403620 | 0.403705 | +0.000085 | 0.548547 | 0.548541 | -0.000005 | True |
| fruit_jelly | patchcore | 0.554869 | 0.554876 | +0.000007 | 0.000989 | 0.000991 | +0.000002 | True |
| rice | tiled_knn | 0.674989 | 0.671935 | -0.003054 | 0.717498 | 0.716936 | -0.000563 | False |
| rice | patchcore | 0.333997 | 0.333998 | +0.000000 | 0.084727 | 0.084727 | +0.000000 | True |
| sheet_metal | tiled_knn | 0.593887 | 0.594118 | +0.000231 | 0.545748 | 0.545169 | -0.000579 | True |
| sheet_metal | patchcore | 0.347378 | 0.347378 | +0.000000 | 0.389595 | 0.389595 | +0.000000 | True |
| vial | tiled_knn | 0.858399 | 0.858401 | +0.000001 | 0.514781 | 0.514563 | -0.000218 | True |
| vial | patchcore | 0.794197 | 0.794197 | +0.000000 | 0.259195 | 0.259195 | +0.000000 | True |
| wallplugs | tiled_knn | 0.468936 | 0.469152 | +0.000216 | 0.360974 | 0.360596 | -0.000378 | True |
| wallplugs | patchcore | 0.420637 | 0.420638 | +0.000000 | 0.053301 | 0.053301 | +0.000000 | True |
| walnuts | tiled_knn | 0.416063 | 0.414363 | -0.001701 | 0.728447 | 0.729957 | +0.001510 | True |
| walnuts | patchcore | 0.664046 | 0.664046 | +0.000000 | 0.458045 | 0.458046 | +0.000000 | True |

Metrics use the same evaluator on both historical and current float16 stored maps.
The absolute per-component AU-PRO/SegF1 tolerance is 0.003. Image identities must match.
A failed category stops subsequent categories until its discrepancy is explained.

**The learned v6 head has not been reproduced by this component check.**
This stage checks reproducibility; it does not establish an accuracy improvement.

Reserved compute envelope: 4.056 USD of the 8 USD stage cap.
Estimated completed active compute: 3.782 USD; excludes unrecorded failed calls, startup, idle and storage.
Completed reservations may release unused timeout through checksum-pinned settlement entries.
Unfinished calls retain their full reservation. Billing can lag execution.

Raw maps and fitted banks remain in the private Modal result volume.
Per-category metrics and provenance: [studies/modal/baseline/](studies/modal/baseline/).

## Rice numerical investigation

Operative provenance gate: **True**. Train/validation/public-test contents,
public split IDs, model settings, transform, seed and evaluator match the historical controls.
The original dataset listing additionally included private splits, which this round deliberately omits.
Cloud checkpoint bytes match the M01 pin. The historical RTX 3050 bank/checkpoint is not available
in the current workspace/cache for a direct byte comparison.

The backend diagnostic used 12 frozen normal-validation images and the same fitted A10 bank.
The default inference reproduced its cached float16 maps exactly.

| Query backend | Relative RMS error vs historical maps | Maximum error vs cached A10 maps |
|---|---:|---:|
| default | 1.259532% | 0.00000000 |
| math | 1.259676% | 0.03710938 |
| efficient | 1.219760% | 0.03564453 |

Best validation error reduction: 3.16%; the frozen trigger for a backend refit was 25%.
No alternative backend is adopted. Changing the query backend alone does not explain the discrepancy.
Training-backend and other platform effects remain unresolved.

Different SDPA implementations can produce different floating-point outputs;
see the [PyTorch SDPA documentation](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html).

Fit-repeat controller: **baseline_diagnostics_completed**; phase `wallplugs-evaluate`.
It checks exact bank/mean/norm equality after fitting again with seed 0 on the same A10 configuration.
Only a repeatable fit permits completion of the last wallplugs baseline control as a diagnostic.
**The failed historical rice gate remains failed; historical-recipe promotion stays on hold.**
A separately registered matched-A10 pilot on fruit_jelly is tracked in [report 17](17-modal-matched-head-pilot.md).

Full A10 fit-repeat gate: **True**.
Exactly equal saved bank/mean/norm arrays: 12/12.
Maximum difference on the same 12 float16 validation maps: 0.0.
This establishes repeatability of the current A10 control, while the historical-platform difference remains unresolved.
