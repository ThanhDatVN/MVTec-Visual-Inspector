# Native CNN normal model pilot

3 December 2026, Asia/Saigon. Reused public development data, two categories, one seed.

Primary local-PCA standalone gate: **FAIL**. Conditional fusion evaluated: **False**.

## Matched feature comparison

R3 WRN50-2 ImageNet V1 layer2, native resolution, 512-dimensional fp16 descriptors and 3x3 pooling remain fixed.
Global PCA, eight local PCAs and pooled OAS use 65,536 pre-coreset descriptors, equally sampled from 64 normal originals per category.
KNN uses the existing 10k coverage coreset from the same pool; different sampling weights are part of the scorer change, not additional normal images.

| Category | CNN KNN | CNN+DINO control | Global PCA | Local PCA | OAS |
|---|---:|---:|---:|---:|---:|
| sheet_metal | 0.554306 | 0.621100 | 0.166631 | 0.132188 | 0.082633 |
| wallplugs | 0.472047 | 0.620293 | 0.060030 | 0.076720 | 0.045477 |
| Macro | 0.513177 | 0.620696 | 0.113331 | 0.104454 | 0.064055 |

| Subset macro | CNN KNN | CNN+DINO control | Global PCA | Local PCA | OAS |
|---|---:|---:|---:|---:|---:|
| regular | 0.591299 | 0.683548 | 0.153112 | 0.164998 | 0.082108 |
| shift | 0.506197 | 0.616189 | 0.115530 | 0.105974 | 0.066556 |

The primary comparison was registered as local PCA versus CNN KNN, with macro gain >=0.015, worst category >=-0.02 and nonnegative regular/shift macro changes.
Global PCA and OAS are secondary observations. A strong standalone result does not establish a gain over the fused control or v6.

## Normal gates and scoring

Both fits passed the predeclared eight-cluster coverage and float64 PCA/OAS numerical checks. Query gates used full-frame validation normals before any public query image.
On two normal images per category, first 64 query descriptors were checked against CPU float64 scorers. KNN was replayed against frozen fp16 map checkpoints.

| Category | Normal images | Peak normal VRAM GiB | KNN max relative RMS | Scorer CPU/GPU max relative RMS |
|---|---:|---:|---:|---:|
| sheet_metal | 19 | 1.364 | 0.00021297 | 0.000000358 |
| wallplugs | 33 | 1.493 | 0.00023570 | 0.000000245 |

Normal gates establish arithmetic/geometry feasibility, not a normal FPR guarantee. Native grid scores are interpolated, blurred with sigma4 native pixels, and stored as float32 quarter maps.
The new maps retain float32 grid scores while old KNN checkpoints used fp16 grids. CPU evaluation reconstructs native pixels with the identical frozen evaluator, 512 thresholds, seed0 and 2M sampled negatives.
All 12 frozen CNN/control category/subset metrics replay exactly. New query RGB, map blobs and GT are checked against registered hashes. No binary masks are generated.

## Conditional composition

The standalone primary gate failed, so no fusion score or weight sweep was computed. Retain the frozen CNN+DINO control for the next matched experiment.

## Recovery and resources

An initial normal query failed before image access because the fit summary overwrote the NPZ cache marker at the same filename.
A registered metadata-only repair streamed both fitted NPZ SHA values, copied the original receipts to fit-receipt.json, restored markers and read them back.
Numerical sources, model binaries, scorer parameters and original query identity stayed unchanged. The original failed reservation remains in the same query ledger.

| Phase | Cap USD | Held reservations USD | Completed worker active USD | Failed worker active USD |
|---|---:|---:|---:|---:|
| fit | 0.75 | 0.173882 | 0.005074 | 0.000000 |
| query | 2.00 | 1.833110 | 0.200906 | 0.004215 |

Worker active estimates exclude controller, startup/build, storage and egress; they are not invoices. Both study root calls finished, and explicitly identified apps were stopped with zero active tasks.
Local targeted checks: **21 passed**; Ruff passed. Source/identity/accounting audit passed. Production src and the frozen baseline were unchanged.

## Further technical decisions

Use the measured scorer behavior to choose the next hypothesis; do not select an unregistered fusion policy from these public scores.
Normal-only feature adaptation, context-conditioned reconstruction and retrieval are described with paper/code audits in [the development proposal](../docs/21-paper-guided-improvements.md).
Historical rice reproduction remains failed. Two reused categories cannot establish private top100 rank, mask quality or full v6 improvement.

Receipts: [summary](studies/modal/native-normal-models/summary.json), [artifact audit](studies/modal/native-normal-models/artifact-audit.json),
[query result](studies/modal/native-normal-models/query-result.json), [fit result](studies/modal/native-normal-models/fit-result.json),
[metadata repair](studies/modal/native-normal-models/marker-repair.json) and phase budget/shutdown receipts in the same directory.
