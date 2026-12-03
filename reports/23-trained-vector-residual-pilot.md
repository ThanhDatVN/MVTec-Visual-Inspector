# Trained scalar and vector residual pilot

2026-12-03, Asia/Saigon. Can, sheet_metal and wallplugs; one seed; reused public development categories.

Execution status: **completed**, phase `trained_vector_development_result`.

## Fixed experiment

DINOv3 H+ blocks 7/15/23/31; 10,000 reference vectors per block, matching in all 1,280 dimensions.
For each category, 96 original training normals are partitioned into bank 48 / head train 32 / head holdout 16.
All derivatives remain with their original. No head-training original or descendant appears in the reference bank.
Each head uses the same crop, record order, common-layer initialization, WRN/RGB detail features and optimizer schedule.
The scalar branch receives L2 distance and cosine; the vector branch receives 1,280 absolute residual channels and cosine.
The decoder has 252,673 scalar versus 580,097 vector parameters. This comparison changes both representation and parameter count;
a positive result would require a capacity control before attributing the gain solely to residual information.

1,000 AdamW steps per head, batch 1, learning rate 0.001, weighted BCE plus soft Dice.
Stable-v2 synthetic defects are used in optimizer updates. Ring defects are excluded from optimizer updates but used for
checkpoint selection and calibration; ring performance is therefore a selection diagnostic rather than an untouched family test.
Checkpoint loss is evaluated every 100 steps on 8 of the 16 held-out originals. Channel statistics use only the 32 training originals.

Native tiles are 1,024 pixels, DINO input 640 pixels, head output 512 pixels, followed by bilinear native probability reconstruction.
Full-frame inference uses the same native tile context with central ownership.
A fixed threshold grid 0.05..0.95 must meet empirical normal image FPR <=0.10 and pixel FPR <=0.001, including gain derivatives.
Choose the best worst-family synthetic F1 among feasible thresholds; require that F1 >=0.10 for both heads.
A category failing calibration stops before public feature access. Gates are never relaxed after observing results.

Protocol `83cf6f6`; worker implementation `0a11158`. Exact source hashes, partitions, manifests and checkpoint pins are in `launch.json`.
The M02 full-bank anchor is a separately identified historical mask receipt; this subset-bank pilot is not a v6/LR2 reproduction.

## Training and calibration

| Category | Head | Optimizer steps | Selected step | Holdout loss | Threshold | Worst-family F1 | Normal image / pixel FPR | Calibration |
|---|---|---:|---:|---:|---:|---:|---|---|
| can | scalar | 1000 | 1000 | 0.52753 | 0.85 | 0.5064 | 0 / 0 | passed |
| can | vector | 1000 | 1000 | 0.56458 | None | n/a | no feasible threshold | no_normal_feasible_threshold |
| sheet_metal | scalar | 1000 | 1000 | 0.88285 | None | n/a | no feasible threshold | no_normal_feasible_threshold |
| sheet_metal | vector | 1000 | 1000 | 0.89263 | None | n/a | no feasible threshold | no_normal_feasible_threshold |
| wallplugs | scalar | 1000 | 900 | 0.68615 | None | n/a | no feasible threshold | no_normal_feasible_threshold |
| wallplugs | vector | 1000 | 1000 | 0.71061 | 0.95 | 0.3208 | 0.04082 / 2.195e-07 | passed |

Empirical FPR is measured on this small calibration set and does not establish a population-level false-alarm guarantee.

![Held-out loss and native calibration](figures/vector_residual_training.png)

Registered three-category pilot verdict: **FAIL**.

The complete paired public comparison was blocked by the registered calibration gate.
A failed family or infeasible threshold is a failed candidate, not a public accuracy estimate.

| Safeguard | Pass |
|---|---|
| all_three_paired_public_evaluations | False |
| all_normal_synthetic_calibrations | False |

## Synthetic label visibility

Local normal-only diagnostic: NumPy 2.4.6, OpenCV 5.0.0; 384 generated crops, zero public images.
This reconstructs the registered generator on the same original normals; it does not alter the active training protocol.

| Category | Role / family | Unchanged labeled pixels | Labeled pixels with max RGB change <8 | Entirely invisible records |
|---|---|---:|---:|---:|
| can | head_train/stable | 4.81% | 5.53% | 0 / 96 |
| can | head_holdout/stable | 0.03% | 4.76% | 0 / 16 |
| can | head_holdout/ring | 0.00% | 0.00% | 0 / 16 |
| sheet_metal | head_train/stable | 1.71% | 22.37% | 0 / 96 |
| sheet_metal | head_holdout/stable | 1.61% | 22.62% | 0 / 16 |
| sheet_metal | head_holdout/ring | 0.00% | 0.10% | 0 / 16 |
| wallplugs | head_train/stable | 3.76% | 40.71% | 0 / 96 |
| wallplugs | head_holdout/stable | 1.89% | 20.65% | 0 / 16 |
| wallplugs | head_holdout/ring | 0.00% | 0.00% | 0 / 16 |

## Frozen can normal coverage diagnosis

Registered after the vector calibration failure as `c8cfbb9`; same weights, bank, normalization and probability thresholds.
Sixteen original-separated training normals are compared as selected cached crops and as complete native images.
Zero optimizer updates, zero public images, and no new operating point. Threshold 0.95 is only the highest registered diagnostic value.

| Head | Crop normal FP images / 16 | Full-frame normal FP images / 16 | Crop / full FP pixels | Selected-owner probability max error |
|---|---:|---:|---|---:|
| scalar | 0 | 0 | 0 / 0 | 0 |
| vector | 1 | 4 | 256 / 1936 | 0 |

Owner parity compares the same output pixels from the same 1,024-pixel model context.
A larger full-frame false-alarm count can reveal unseen spatial coverage; remaining validation differences are not identified as lighting effects by this probe.

At the scalar head's actual frozen threshold **0.85**, normal false-alarm captures are **0/16 crop -> 0/16 full-frame**.
This is the same 16 normal originals with added spatial coverage, not an independent accuracy test or a threshold retune.


## Practical next experiments

1. Prioritize normal spatial coverage when calibration fails: sample all native windows of each training normal while
   retaining the original 40% normal/gain and 60% synthetic step mixture. Keep bank, channel statistics and head fixed
   to isolate coverage; calibrate both controls on full-frame holdout and true-validation normals.
   Audit generator labels against actual changed pixels and stratify weak/medium/strong contrast and thin defects.
   Preserve weak-defect coverage rather than making every synthetic defect easy. Reserve an untouched third family.
2. Test a constrained feature-space synthesis arm inspired by GLASS: frozen encoder, bounded gradient-ascent perturbations
   around normal features, then a small discriminator. Pair it with image-space defects and compare to image synthesis alone.
   This is a proposed adaptation, not a reproduced GLASS result or an established improvement on AD 2.
   [Original paper](https://arxiv.org/abs/2407.09359), [author implementation](https://github.com/cqylunlun/GLASS).
3. If the vector arm passes both controls, run a capacity-matched scalar ablation and then the frozen eight-category confirmation.
   Otherwise stop this decoder recipe and use the full-dimensional released ISVL++ checkpoint as a separate reference.
   [Author repository](https://github.com/ISVL119/isvl-plusplus).
4. Preserve v6 while testing a continuous-map supplier separately from the mask decision; the earlier native CNN improved
   continuous AU-PRO but failed SegF1, so map ranking alone cannot justify replacing masks.

## Resources and verification

New training cap **7.20 USD**, within the **8.00 USD** vector envelope including the prior 0.80 USD smoke cap.
Held timeout reservations **4.3650 USD**; measured completed active worker compute **1.8932 USD**; failed active compute **0.0000 USD**.
These resource estimates exclude startup/build/storage/egress, controller and unrecorded preempted time; they are not invoices.
Failed reservations remain held; gross SDK workspace metering can lag and includes other activity.
Banks, residual caches, optimizer states, fitted weights and any native public PNGs remain in the private account-3 results volume.
Source under src/, production recipes and v6 are unchanged. The historical rice gate remains failed.
No private submission or verified top-100 leaderboard position is produced by this development pilot.

A separate future hypothesis is a calibration-driven expert router: choose a head only when its normal/synthetic gate passes,
then use a frozen fallback otherwise. Can favors scalar feasibility while wallplugs favors vector feasibility in this run.
Any such router needs a newly registered global selection rule and independent calibration checks; it is not a waiver of this failed paired pilot.

**1 worker reservation(s)** have no terminal timing receipt; their full timeout reservations remain included.
This includes preempted work, which cannot be priced from completed-worker timings alone.

Final snapshot: **0 active pilot tasks**; workspace gross **3.1952 USD**.

Collected provenance/curve/count consistency audit: **passed**.
The audit checks registered source hashes, 224 record roles per category, 10k bank receipts, NN replay, fitted statistics IDs,
calibration reproduction and any per-image count totals. It does not download or independently rehash private binary model artifacts.

Local targeted checks: **46 passed**; Ruff: **passed**.
