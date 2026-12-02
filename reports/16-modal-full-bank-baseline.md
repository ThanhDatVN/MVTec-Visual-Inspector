# Full-bank Modal component reproduction

Date: 2026-12-02; stage M02a.

Status: **in_progress**. Evaluated 1/8 categories.

Protocol: `configs/experiments/modal/baseline-v1.yaml`, frozen in commit `1d45db3`.
The CPU data-transport amendment was committed in `3614531`; model settings and input bytes are unchanged.
A10, tile batch 2, seed 0; full train normals, validation normals and test_public.
All dataset contents match the M00 frozen manifest. Private splits are excluded.

The AD 2 public tests have already been used for development; this is not a new held-out evaluation.

| Category | Component | Reference AU-PRO | Current AU-PRO | Delta | Reference SegF1 | Current SegF1 | Delta | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---|
| sheet_metal | tiled_knn | 0.593887 | 0.594118 | +0.000231 | 0.545748 | 0.545169 | -0.000579 | True |
| sheet_metal | patchcore | 0.347378 | 0.347378 | +0.000000 | 0.389595 | 0.389595 | +0.000000 | True |

Metrics use the same evaluator on both historical and current float16 stored maps.
The absolute per-component AU-PRO/SegF1 tolerance is 0.003. Image identities must match.
A failed category stops subsequent categories until its discrepancy is explained.

**The learned v6 head has not been reproduced by this component check.**
This stage checks reproducibility; it does not establish an accuracy improvement.

Reserved compute envelope: 1.007 USD of the 8 USD stage cap.
Estimated completed active compute: 0.277 USD; excludes unrecorded failed calls, startup, idle and storage.
Unfinished calls retain their full reservation. Billing can lag execution.

Raw maps and fitted banks remain in the private Modal result volume.
Per-category metrics and provenance: [studies/modal/baseline/](studies/modal/baseline/).
