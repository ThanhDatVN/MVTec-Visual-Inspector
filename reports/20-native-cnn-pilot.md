# Matched native-resolution CNN pilot

Registered and measured: 2026-12-03, Asia/Saigon. Repeated-use public development data, one seed.

Status: **completed**, phase `native_cnn_paired_result`.

Paired macro **SegF1 0.5587 -> 0.5134**; **ClassF1 0.8205 -> 0.8162**; **AU-PRO@0.05 0.5399 -> 0.6207**.
Registered pilot verdict: **FAIL**.

## Fixed comparison

Workspace 3; sheet_metal and wallplugs. WRN50-2 ImageNet V1, layer2 only, 512-dimensional descriptors.
The two arms use the same 64 hash-selected normal originals and 1,024 normalized-lattice positions per original.
A seed-0 Gaussian projection to 128 dimensions is used only to select each 10,000-vector greedy coreset.
Nearest-neighbor distances use all 512 dimensions in float32; stored descriptors and raw maps use float16.
Full-frame resize1280 is compared with full-frame native input. Both banks are saved before test feature access.
Both arms smooth at sigma 4 native pixels, normalize with normal-validation P95, and max-fuse with the same SHA-pinned current M02 DINO maps.
The v5 mask policy is unchanged; the P95x1.3 threshold is fitted on normal validation only.
This matched subset control differs from the historical full-bank WRN branch. Its comparison isolates resolution within this pilot;
it does not reproduce v6. Full-bank M02 mask scores are shown separately as context.

Protocol: `configs/experiments/modal/native-cnn-pilot-v1.json` (commit `570a4df`).
Model/evaluation implementation was committed as `4030d90` before GPU execution.
The first CPU evaluation stopped because a relative recipe path resolved under `/root`.
Commit `24f9b9e` resolves the existing recipe under `/workspace`; it changes no model or arithmetic.
The same directory, completed sheet_metal bank/prediction receipts and original reservations were retained.
The failed attempt remains in `attempts/`; no pilot test metric had been returned before this fix.

## Public results

| Category | Resize SegF1 | Native SegF1 | Delta | Resize ClassF1 | Native ClassF1 | Resize / native AU-PRO | M02 full-bank SegF1 anchor |
|---|---:|---:|---:|---:|---:|---|---:|
| sheet_metal | 0.5593 | 0.5611 | +0.0019 | 0.8911 | 0.8824 | 0.5713 / 0.6211 | 0.5510 |
| wallplugs | 0.5581 | 0.4656 | -0.0925 | 0.7500 | 0.7500 | 0.5086 / 0.6203 | 0.7426 |

Context-only M02 full-bank two-category macro: SegF1 **0.6468**, ClassF1 **0.8347**, AU-PRO **0.5605**.
This uses the historical full WRN branch and full-mask-screen receipts; its AU-PRO uses reloaded float16 fused maps.
It is not the matched subset control or the LR2 continuous-map branch used by v6.


| Subset | Resize macro SegF1 | Native macro SegF1 | Delta | Resize macro ClassF1 | Native macro ClassF1 |
|---|---:|---:|---:|---:|---:|
| all | 0.5587 | 0.5134 | -0.0453 | 0.8205 | 0.8162 |
| regular | 0.6189 | 0.6372 | +0.0183 | 0.8295 | 0.8162 |
| shift | 0.5512 | 0.5020 | -0.0492 | 0.8188 | 0.8162 |

| Category | Normal false positives resize / native | Normal images | Validation mask threshold resize / native |
|---|---|---:|---|
| sheet_metal | 22 / 24 | 24 | 1.34022 / 1.3396 |
| wallplugs | 60 / 60 | 60 | 1.36121 / 1.35119 |

wallplugs shift SegF1 falls **0.5350 -> 0.4341**: false-positive pixels **802,103 -> 1,467,640**, while false-negative pixels **349,417 -> 324,458**.
This suggests a transfer problem at the fixed normal-derived mask operating point under capture shift, despite improved continuous ranking.
It does not identify a validated replacement threshold.


Macro SegF1 delta **-0.0453**, object-paired 95% interval **[-0.0630, +0.0109]**.
10,000 resamples, seed 20261203, normal/anomalous original objects sampled separately within category; all captures stay together.
These are descriptive development intervals. The registered two-category pilot uses point safeguards and does not require a positive interval.

## Registered safeguards

| Check | Pass |
|---|---|
| registered_categories | True |
| macro_segf1 | False |
| worst_category_segf1 | False |
| macro_aupro | True |
| macro_classf1 | False |

All safeguards must pass together. No category, mask threshold, encoder layer or fusion setting is selected after observing these results.
Primary SegF1 pools native pixel counts within category; primary ClassF1 uses nonempty submitted masks as rejection decisions.
AU-PRO is evaluated on continuous fused maps with the existing 512-threshold, 2-million-negative-sample evaluator.
All-image AU-PRO is reported; regular/shift rows above report primary mask metrics.
Native PNG masks and per-image paired counts are retained in the private results volume.
Saved fused NPZ maps are float16; primary masks and AU-PRO were computed before that final fused-map quantization.

Independent local artifact audit: **passed**, **528 native mask PNGs**.
Downloaded masks reproduce every per-image pixel/image count exactly on manifest-matched local public ground truth.
Both bank SHA-256 values, 10,000 unique coreset indices, bank shapes and matched normal IDs were also checked.

## Normal-only geometry and bank audit

| Category | Normal probe peak GiB resize / native | Entire GPU stage seconds | Identical selected normal IDs | Bank shape in both arms |
|---|---|---:|---|---|
| sheet_metal | 0.388 / 1.463 | 158.41 | True | 10000 x 512 / 10000 x 512 |
| wallplugs | 0.541 / 1.576 | 285.52 | True | 10000 x 512 / 10000 x 512 |

The 20 GiB gate is checked on the largest selected training/validation normal before test inference.
The recorded GPU stage duration includes both arms, bank construction, inference and checkpoint writes; it is not per-arm inference latency.

Decision: do not promote this native branch. It failed at least one frozen safeguard; retain the production recipe.
Historical rice reproduction remains failed. No private submission or verified leaderboard rank is produced by this pilot.

The continuous-map gain motivates a separate future map-supplier comparison against the frozen LR2/v6 continuous branch,
with the existing v6 masks held fixed. It is not evidence that this max-fused CNN map beats LR2.
A mask-calibration experiment should fit its rule on normal/synthetic holdout and lock it before public scoring.
Neither follow-up has been run here; changing the failed pilot after observing public metrics would be a new development experiment.

## Resources and validation

Registered cap: **4.00 USD**; retained timeout reservations: **2.038 USD**.
Measured completed active worker compute: **0.248 USD**; measured failed compute: **0.001 USD**.
These are resource estimates, not invoices; image builds, startup, storage, egress, controllers and unrecorded preempted work are excluded from measured active worker compute.
Failed timeout reservations stay held. Actual workspace gross metering and final task snapshots are saved separately.
Local geometry, safeguard, bootstrap, resume, budget, checkpoint and license checks: **25 passed**, without importing local Torch.
Real CNN execution runs on the pinned Modal Linux/PyTorch image. No source or production recipe under `src/` was changed.

Final workspace-3 reported gross metering: **0.6345 USD**.
Gross workspace metering can lag and includes other activity in the billing period; credits/net charge are separate.
