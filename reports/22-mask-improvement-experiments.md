# Component mask screen and vector decoder feasibility

Latest continuation (04 December 2026): [R30/R31 fixed-reference NN](36-fixed-reference-nn.md).
The normal-only directional projection failed its signal-preservation gate; the separately
preregistered raw-NN/PCA comparison also failed (macro0.527664 versus0.658340). These
map experiments do not establish new mask F1 or replace the historical results below.

Registered and run: 2026-12-03, Asia/Saigon. Public development evidence.

CPU mask status: **completed**, phase `eight_category_mask_result`.
Normal-only residual smoke status: **completed**.

## Fixed CPU mask experiment

The candidate restores a pre-erosion component only when erosion deletes all its pixels.
All other v5 arithmetic, P95x1.3 normal threshold, morphology, image mark and source maps remain fixed.
The global candidate was fixed before public-model scoring. All eight normal gates must pass before any candidate test image is scored.
Protocol: `configs/experiments/modal/component-preserving-mask-screen-v1.json`, code committed in `90beec8`.
Frozen current M02/v5-style controls are used. This does not reproduce the historical v6 LR2 system or waive the rice drift.

| Category | Normal pixel FPR increase | Pass |
|---|---:|---|
| can | 0 | True |
| fabric | 0 | True |
| fruit_jelly | 6.77369098e-07 | True |
| rice | 0 | True |
| sheet_metal | 0 | True |
| vial | 2.34733174e-06 | True |
| wallplugs | 0 | True |
| walnuts | 0 | True |

Registered per-category maximum increase: 0.00001. Image decisions and control-mask containment must remain unchanged.

Eight-category macro **SegF1 0.609422 -> 0.609411**; ClassF1 **0.805180 -> 0.805180**.
Registered development-screen verdict: **FAIL**.

| Category | Control SegF1 | Candidate SegF1 | Delta | Control / candidate ClassF1 |
|---|---:|---:|---:|---|
| can | 0.000111 | 0.000111 | -0.000000 | 0.714286 / 0.714286 |
| fabric | 0.949961 | 0.949961 | +0.000000 | 0.753247 / 0.753247 |
| fruit_jelly | 0.547206 | 0.547184 | -0.000022 | 0.857143 / 0.857143 |
| rice | 0.723033 | 0.723033 | +0.000000 | 0.850575 / 0.850575 |
| sheet_metal | 0.551040 | 0.551017 | -0.000023 | 0.913706 / 0.913706 |
| vial | 0.597759 | 0.597713 | -0.000046 | 0.857143 / 0.857143 |
| wallplugs | 0.742602 | 0.742602 | +0.000000 | 0.755760 / 0.755760 |
| walnuts | 0.763665 | 0.763665 | +0.000000 | 0.739583 / 0.739583 |

Object-paired macro SegF1 delta 95% interval: **[-0.000025, -0.000004]**.
10,000 class-stratified resamples, seed 20261203. Captures of one original object stay together.
All public categories have prior development use; this interval does not establish independent confirmation.

| Registered safeguard | Pass |
|---|---|
| all_categories | True |
| normal_gate | True |
| macro_segf1 | False |
| worst_category | True |
| macro_classf1 | True |
| image_decisions_identical | True |
| maps_byte_identical | True |
| control_counts_exact | True |
| paired_ci | False |

Continuous NPZ/prediction files are copied byte-for-byte from the canonical report-19 control to both arms.
AU-PRO is therefore the same stored control value; it was not recomputed for a mask-only change.
Mask counts use the original unquantized fused component arithmetic, with exact control pixel/image totals checked against report 19.

All control per-image counts and IDs also match the canonical report-19 paired counts exactly.

Independent CPU artifact audit: **passed**, **2168 native PNGs** read back with GT and all per-image counts recomputed exactly.

Decision: do not replace the global mask policy; the registered safeguards did not all pass.
Across the 1,084 scored images, pixel changes are TP **+80**, FP **+2,192**, FN **-80**.
The large ideal-GT replay benefit did not transfer to real model maps; avoid further public tuning of this morphology proposal.

## Full-dimensional residual normal smoke

Protocol: `configs/experiments/modal/vector-residual-normal-smoke-v1.json`, within the planned 8 USD vector stage.
Only six checksum-verified train/good images are uploaded: one bank-only and one disjoint head-training original per category.
All 96 source IDs are assigned fixed disjoint 48/32/16 roles; the smoke embeds only the first native window of each of the six images.
Full-image tile ownership is checked geometrically; this is not full-image test inference.
M01 DINOv3 H+ and WRN checkpoint hashes are verified. DINO uses 1,280 channels, four blocks and a 40x40-token grid.
The indexed NN replays the frozen centered-fp16/fp32 distance arithmetic with a 1,600-row real normal bank per block.
Scalar inputs are L2/cosine; vector inputs are 1,280 absolute residual channels plus cosine. Compression is after residual construction.
Both decoders share the common FPN/WRN/RGB-layer initial weights. Their input-projection parameter counts differ.

| Category | Peak allocated VRAM GiB | Maximum NN relative RMS | Scalar parameters | Vector parameters | Output HxW |
|---|---:|---:|---:|---:|---|
| can | 2.4249 | 0 | 252,673 | 580,097 | 512 x 512 |
| sheet_metal | 2.4249 | 0 | 252,673 | 580,097 | 512 x 512 |
| wallplugs | 2.4245 | 0 | 252,673 | 580,097 | 512 x 512 |

Both heads complete a finite forward/backward diagnostic without an optimizer step.
**Zero training updates and zero test images**: this proves geometry/arithmetic feasibility, not segmentation accuracy.
The first two launcher attempts lacked local NumPy/project imports; both stopped before remote worker calls.
Commits `404c7f8` and `171428d` fix only launcher dependencies. The successful run keeps its own model/source hashes.

## Resources and remaining work

| Experiment | Cap USD | Retained reservations USD | Completed active estimate USD | Failed active estimate USD |
|---|---:|---:|---:|---:|
| CPU mask | 0.60 | 0.5661 | 0.0709 | 0.0000 |
| Normal vector smoke | 0.80 | 0.3623 | 0.0110 | 0.0000 |

Active estimates exclude controllers, builds, startup, storage, egress and preemptions without a timing receipt; they are not invoices.
The smoke sub-envelope is part of the proposed 8 USD vector stage, not an extra training budget.
Full 10k-row banks, original-separated synthetic caches, trained scalar/vector heads and calibrated three-category public evaluation remain to implement.
Production v6 and historical caches remain unchanged. No private submission or verified top-100 rank is produced here.

Mask workspace 1: final R4 task count **0**, reported monthly gross metering **8.8602 USD**.
Vector workspace 3: final R4 task count **0**, reported monthly gross metering **0.6251 USD**.

Workspace metering can lag and includes earlier work/storage; credits and net billing are separate.
Local gate, geometry, bootstrap, checkpoint, safeguard and license checks: **36 passed**.
