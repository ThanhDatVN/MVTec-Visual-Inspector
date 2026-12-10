# Round 3: contextual retrieval, normal adaptation, reconstruction and eight-category 7B confirmation

Registered and executed on 2026-12-03 and 2026-12-04, Asia/Saigon. Individual receipts retain precise dates and times.

Research only: production `src/` and recipes are unchanged. No private submission or top-100 claim.
Historical M02 rice reproduction gate remains FAIL (delta -0.0030538, 7/8 passed); no v6/LR2 cache reproduction has been established.

## Scope and preregistration

R11 fixed bounded composition was already observed on two development categories: macro AU-PRO 0.7034463024 versus 0.6206961148.
`F7 = B + 0.1*clip(PCA7B-1, 0, 3)*(B>=1)`, with `B=max(nativeCNN/P95, frozenM02DINO/P95)`.
The new two-category branches use the same 264 previously used public images. The eight-category extension uses 1,084 public images; none is an untouched test set.
No test-selected weights, thresholds, learning rates, ranks, spatial radii or checkpoints. All normal gates precede new public feature queries.

| Study | Account | State | Phase |
|---|---:|---|---|
| [round3-eight-preflight](studies/modal/round3-eight-preflight/launch.json) | 1 | completed | profile |
| [round3-normal-pairs](studies/modal/round3-normal-pairs/launch.json) | 3 | completed | normal_pairs |
| [round3-context](studies/modal/round3-context/launch.json) | 3 | completed | result |
| [round3-adapter](studies/modal/round3-adapter/launch.json) | 3 | completed | result |
| [round3-decoder](studies/modal/round3-decoder/launch.json) | 3 | completed | result |
| [round3-eight](studies/modal/round3-eight/launch.json) | 1 | completed | eight_category_result |
| [round3-gpu-cost](studies/modal/round3-gpu-cost/launch.json) | 3 | completed | result |
| [round3-gpu-extension](studies/modal/round3-gpu-extension/launch.json) | 3 | completed | result |
| [round3-h100-parity](studies/modal/round3-h100-parity/launch.json) | 3 | completed | result |
| [round3-max3](studies/modal/round3-max3/launch.json) | 1 | completed | result |

## Eight-category normal geometry

Pinned public timm DINOv3 7B weights, native rectangular frames, edge padding to a multiple of 16, blocks38/39. A100-80GB BF16 encoder; allocated memory excludes driver/reserved memory.

| Category | Native W x H | Forward seconds | Allocated GiB | Pass |
|---|---|---:|---:|---|
| can | 2232 x 1024 | 1.0174 | 13.4522 | True |
| fabric | 2448 x 2048 | 2.7006 | 14.5329 | True |
| fruit_jelly | 2100 x 1520 | 1.4736 | 13.8150 | True |
| rice | 2448 x 2048 | 2.6954 | 14.5329 | True |
| sheet_metal | 4224 x 1056 | 2.2888 | 14.3115 | True |
| vial | 1400 x 1900 | 1.1615 | 13.6075 | True |
| wallplugs | 2448 x 2048 | 2.6908 | 14.5329 | True |
| walnuts | 2448 x 2048 | 2.6997 | 14.5329 | True |

One largest selected normal frame per category after a 256px warmup. These are feasibility observations, not accuracy or sustained end-to-end throughput.

## Normal-only feature pairs

Same64 original R3 normals/category, 1,024 lattice positions per full native frame, gains0.75/1.25 using rounded clipped uint8 RGB.
First48 originals fit, last16 hold out, in the frozen R3 order; every gain of an original shares its role. Regular features reuse the original cache.

| Category | Fit originals | Holdout originals | Gain1 replay relative RMS | Pass |
|---|---:|---:|---|---|
| sheet_metal | 48 | 16 | [0.0, 0.0] | True |
| wallplugs | 48 | 16 | [0.0, 0.0] | True |

## Isolated two-category branches

[CPR](https://arxiv.org/abs/2308.06748) motivates image histogram retrieval followed by nearby spatial matching. R17 tests full65536-pool global NN, radius0.15, and top8 normal images plus radius0.15, with no learned CPR metric or foreground model.
[ReConPatch](https://arxiv.org/abs/2305.16713v3) motivates adapting frozen descriptors. R18 tests a near-identity rank64 linear adapter trained with gain consistency and normal relation preservation, against a matched cosine-NN bank with identical point identities from48 originals. It is not the paper objective or a reproduction.
[Dinomaly2](https://arxiv.org/abs/2510.17611v3) motivates normal feature reconstruction. R19 isolates dropout0 versus0.2 in a small CNN feature MLP512-128-512. This diagnostic does not reproduce its transformer decoder architecture.

Each branch needs macro AU-PRO +0.015, worst category >=-0.02 and nonnegative regular/shift macro deltas against its matched control, and candidate macro >= original CNN.
Only a passing primary branch may add its registered bounded bonus to F7. No unconditional stacking or post-result weight search.

### round3-context


| Scorer | Macro all | Macro regular | Macro shift |
|---|---:|---:|---:|
| cnn | 0.5131767979 | 0.5912992141 | 0.5061974732 |
| control | 0.6206961148 | 0.6835476204 | 0.6161886806 |
| f7 | 0.7034463024 | 0.7393494461 | 0.7026091944 |
| global | 0.5174948557 | 0.5881624059 | 0.5093810627 |
| spatial | 0.4557734794 | 0.5112759634 | 0.4494572014 |
| context | 0.3602729993 | 0.3875655443 | 0.3557456854 |

| Category | Matched control | Candidate | Delta |
|---|---:|---:|---:|
| sheet_metal | 0.5381516996 | 0.4826133486 | -0.0555383510 |
| wallplugs | 0.4968380118 | 0.2379326500 | -0.2589053618 |

Primary gate: **False**. Checks: `{"all_categories": true, "control_replay": true, "macro_aupro": false, "not_below_original_cnn": false, "regular_shift": false, "worst_category": false}`.
Conditional fusion evaluated: **False**.

### round3-adapter

- sheet_metal/adapter: normal holdout loss 0.00445537 -> 0.00226682, selected step 1000; fit pass=True.
- wallplugs/adapter: normal holdout loss 0.00370372 -> 0.00154674, selected step 1000; fit pass=True.

| Scorer | Macro all | Macro regular | Macro shift |
|---|---:|---:|---:|
| cnn | 0.5131767979 | 0.5912992141 | 0.5061974732 |
| control | 0.6206961148 | 0.6835476204 | 0.6161886806 |
| f7 | 0.7034463024 | 0.7393494461 | 0.7026091944 |
| cosine | 0.4118934671 | 0.4713955249 | 0.4148212098 |
| adapter | 0.3988532487 | 0.4328209039 | 0.4005144130 |

| Category | Matched control | Candidate | Delta |
|---|---:|---:|---:|
| sheet_metal | 0.4093266379 | 0.3209894233 | -0.0883372145 |
| wallplugs | 0.4144602964 | 0.4767170740 | +0.0622567777 |

Primary gate: **False**. Checks: `{"all_categories": true, "control_replay": true, "macro_aupro": false, "not_below_original_cnn": false, "regular_shift": false, "worst_category": false}`.
Conditional fusion evaluated: **False**.

### round3-decoder

- sheet_metal/plain: normal holdout loss 0.97421592 -> 0.01447922, selected step 1000; fit pass=True.
- sheet_metal/noisy: normal holdout loss 0.97421592 -> 0.01796873, selected step 1000; fit pass=True.
- wallplugs/plain: normal holdout loss 0.96967685 -> 0.01503521, selected step 1000; fit pass=True.
- wallplugs/noisy: normal holdout loss 0.96967685 -> 0.01809665, selected step 1000; fit pass=True.

| Scorer | Macro all | Macro regular | Macro shift |
|---|---:|---:|---:|
| cnn | 0.5131767979 | 0.5912992141 | 0.5061974732 |
| control | 0.6206961148 | 0.6835476204 | 0.6161886806 |
| f7 | 0.7034463024 | 0.7393494461 | 0.7026091944 |
| plain | 0.3346957105 | 0.3578426371 | 0.3351253763 |
| noisy | 0.3655501057 | 0.3886653141 | 0.3665984962 |

| Category | Matched control | Candidate | Delta |
|---|---:|---:|---:|
| sheet_metal | 0.3929509127 | 0.4329687240 | +0.0400178113 |
| wallplugs | 0.2764405084 | 0.2981314875 | +0.0216909791 |

Primary gate: **False**. Checks: `{"all_categories": true, "control_replay": true, "macro_aupro": true, "not_below_original_cnn": false, "regular_shift": true, "worst_category": true}`.
Conditional fusion evaluated: **False**.

## Execution recoveries

R18 original sheet_metal CPU scoring reached its400s timeout. Its reservation and incomplete attempt remain held. No model fit, features, maps or chosen checkpoints were changed.
The recovery recomputes only candidate AU-PRO arrays. It reuses independently and exactly replayed R19 CNN/B/F7 metrics after requiring identical control/GT inventories, checking the R19 result SHA and every current source blob SHA, and checking the completed source/shutdown audit.
R20 initial serial preparation reached600s before numerical model work. All original42 slots remain held. The I/O-only revision checks all2,652 consumed RGB/GT/DINO/WRN files in8 threads; it reuses the completed R15 SHA verification of the same7B CAS path/size, and skips unused training originals.
Revised preparation completed in28.778385439s. The scope of repeated checks changed, so this is not an isolated parallelism speedup estimate.
Two additional CPU/controller slots fit within the original$14 cap: total held$13.9950477083. Original CNN/PCA/evaluation workers, formulas and registered numerical slots are unchanged.

## Matched normal GPU cost probes

Same R3 wallplugs normal2448x2048, pinned weights/native BF16 encoder,256px warmup and three full-frame synchronized forwards. Live GPU+4CPU+64GiB hourly rates.
A one-normal F64 covariance/eigendecomposition/PCA probe checks feasibility/precision separately. It is not a full training run.
[Modal GPU documentation](https://modal.com/docs/guide/gpu) specifies exact A100 variants and `H100!` to prevent an automatic H200 upgrade. Actual observed torch device names are retained.

| Requested/observed GPU | Median forward s | Forward USD/image | Model loading s | One-normal F64 PCA s | Peak GiB |
|---|---:|---:|---:|---:|---:|
| NVIDIA A10 | 8.223873 | 0.00411468 | 18.2297 | 5.7241 | 14.5329 |
| NVIDIA A100-SXM4-40GB | 2.886488 | 0.00224601 | 45.5715 | 0.9574 | 14.5329 |
| NVIDIA A100-SXM4-80GB | 2.845257 | 0.00253007 | 17.6495 | 0.7075 | 14.5329 |
| NVIDIA H100 80GB HBM3 | 1.471252 | 0.00190086 | 28.0473 | 0.6189 | 14.5347 |

H100 observed steady forward cost is 24.87% lower than A10080 on this one repeated normal frame. Startup varies18-46s and is excluded from that per-image figure, as are controller/build/storage/egress.
A10 is feasible in VRAM but costs1.6263x A10080 per steady forward and its F64 PCA probe is much slower. A lower hourly price does not imply a lower experiment cost.
Cross-GPU BF16 results are not assumed identical: one-frame99%-PCA ranks differ between hardware. Main eight-category accuracy evaluation remains on registered A10080; no GPU switch is selected from public scores.

### H100 reuse of frozen A100 PCA

First two R11 normal validation records per category, unchanged fitted A100 PCA and raw per-layer quarter maps. No public image, refit or recalibration.
Registered gate per image/layer: relative RMS<=0.01 and Pearson>=0.999. A pass covers four normals only, not anomaly accuracy.

| Category/image | Layer | Relative RMS | Pearson | Mean relative bias | Pass |
|---|---:|---:|---:|---:|---|
| sheet_metal/validation/good/000_regular.png | 38 | 0.02009368 | 0.99956432 | -0.00110589 | False |
| sheet_metal/validation/good/000_regular.png | 39 | 0.01590139 | 0.99960713 | -0.00092684 | False |
| sheet_metal/validation/good/001_regular.png | 38 | 0.02005940 | 0.99958291 | -0.00073078 | False |
| sheet_metal/validation/good/001_regular.png | 39 | 0.01616177 | 0.99964027 | -0.00093035 | False |
| wallplugs/validation/good/000_regular.png | 38 | 0.02060111 | 0.99956825 | -0.00037590 | False |
| wallplugs/validation/good/000_regular.png | 39 | 0.01746761 | 0.99947296 | -0.00093797 | False |
| wallplugs/validation/good/001_regular.png | 38 | 0.00989950 | 0.99989671 | -0.00002790 | True |
| wallplugs/validation/good/001_regular.png | 39 | 0.00800916 | 0.99989044 | +0.00082491 | True |

Normal-map compatibility gate: **False**. A failure prevents treating the hardware/cache suppliers as interchangeable; any future H100 recipe needs its own complete fit/calibration and matched accuracy validation.

## Eight-category fixed composition

R3 numerical CNN fork changes only data-root routing and separation of normal/public stages. R11 PCA compute fork changes only data-root routing; native features/scoring reuse the frozen implementation.
All CNN banks and all7B normal calibrations precede new public features. Four workers maximum per phase; a single controller reserves42 unique slots before any spawn.

| Category | B control | PCA alone | Replacement | Bounded primary | Primary delta |
|---|---:|---:|---:|---:|---:|
| can | 0.1856405428 | 0.2209506823 | 0.2226095184 | 0.2474985132 | +0.0618579704 |
| fabric | 0.5023851805 | 0.4982112131 | 0.4984564651 | 0.6063696800 | +0.1039844996 |
| fruit_jelly | 0.4773888166 | 0.4828071209 | 0.4894154883 | 0.5176747410 | +0.0402859244 |
| rice | 0.6741173653 | 0.6765824095 | 0.6767932447 | 0.7248934971 | +0.0507761318 |
| sheet_metal | 0.6210995166 | 0.6337576152 | 0.6338412886 | 0.6885049019 | +0.0674053853 |
| vial | 0.8409326557 | 0.8542120703 | 0.8539974546 | 0.8652134580 | +0.0242808023 |
| wallplugs | 0.6202927131 | 0.6829856076 | 0.6832462608 | 0.7183877028 | +0.0980949898 |
| walnuts | 0.6395245740 | 0.7989696998 | 0.7987236327 | 0.7500169234 | +0.1104923494 |

| Scorer | Macro all | Macro regular | Macro shift |
|---|---:|---:|---:|
| cnn | 0.4205381258 | 0.4673935629 | 0.4151388541 |
| control | 0.5701726706 | 0.6012213613 | 0.5671843787 |
| pca | 0.6060595523 | 0.6181540075 | 0.6049806704 |
| replacement | 0.6071354192 | 0.6234829465 | 0.6060417357 |
| bounded | 0.6398199272 | 0.6549682667 | 0.6390253085 |

reused R11 two categories: B=0.6206961148, bounded=0.7034463024, delta=+0.0827501875.

six category extensions: B=0.5533315225, bounded=0.6186111355, delta=+0.0652796130.

Primary gate: `{"checks": {"all_categories": true, "control_replay": true, "macro_aupro": true, "regular_shift": true, "worst_category": true}, "macro_deltas": {"all": 0.06964725662374782, "regular": 0.05374690540400606, "shift": 0.071840929761945}, "means": {"all": {"candidate": 0.6398199271856772, "control": 0.5701726705619293}, "regular": {"candidate": 0.6549682667454559, "control": 0.6012213613414499}, "shift": {"candidate": 0.6390253084689287, "control": 0.5671843787069837}}, "passes_fusion_pilot": true, "per_category_deltas": {"can": 0.06185797041548785, "fabric": 0.10398449956468137, "fruit_jelly": 0.0402859244319691, "rice": 0.050776131783301315, "sheet_metal": 0.06740538534484342, "vial": 0.024280802315962635, "wallplugs": 0.09809498975193676, "walnuts": 0.11049234938180019}}`.
Two-category CNN/B exact metric replay: **True**.

Fixed normal-calibrated P95x1.3 / unchanged v5 morphology; binary masks are counted, not exported as a submission.

| Category | B SegF1 | Bounded SegF1 | B ClassF1 | Bounded ClassF1 |
|---|---:|---:|---:|---:|
| can | 0.00154336 | 0.00326473 | 0.71428571 | 0.71428571 |
| fabric | 0.58028339 | 0.82325695 | 0.73170732 | 0.73170732 |
| fruit_jelly | 0.52507703 | 0.46149840 | 0.85714286 | 0.85714286 |
| rice | 0.72068898 | 0.62791958 | 0.81081081 | 0.81081081 |
| sheet_metal | 0.56113601 | 0.38804003 | 0.88235294 | 0.88235294 |
| vial | 0.56075080 | 0.58180005 | 0.85714286 | 0.85714286 |
| wallplugs | 0.46556983 | 0.21203278 | 0.75000000 | 0.75000000 |
| walnuts | 0.74782370 | 0.66837092 | 0.77876106 | 0.75000000 |

Aggregate binary-mask metrics must be assessed separately from AU-PRO:

| Composition | Macro SegF1 | Macro ClassF1 | Macro normal-image FPR |
|---|---:|---:|---:|
| control | 0.5203591388 | 0.7977754449 | 0.9750000000 |
| bounded | 0.4707729304 | 0.7941803122 | 1.0000000000 |

The AU-PRO gate passes while the unchanged binary-mask policy regresses in macro SegF1. This is not a production promotion gate. Public normal-image false positives remain a major weakness.

## Parameter-free maximum of three suppliers

R24 was registered as another development composition after R11 and partial R20 category results: `max(B,PCA7B)`, with unchanged normalized R20 arrays. No weight search, model refit or new feature query.
Primary control is the stronger R20 bounded composition. Control metrics reuse its completed source-audited result after result/map/GT SHA checks; the new candidate is scored independently on native pixels.
Mask policy remains v5 morphology and normal-validation P95x1.3, recalibrated for the maximum map before public GT scoring.

| Category | Bounded AU-PRO | Max3 AU-PRO | Delta | Bounded SegF1 | Max3 SegF1 |
|---|---:|---:|---:|---:|---:|
| can | 0.2474985132 | 0.2223350518 | -0.0251634614 | 0.00326473 | 0.00084807 |
| fabric | 0.6063696800 | 0.4996722664 | -0.1066974136 | 0.82325695 | 0.29650859 |
| fruit_jelly | 0.5176747410 | 0.4888126341 | -0.0288621069 | 0.46149840 | 0.30038846 |
| rice | 0.7248934971 | 0.6820193361 | -0.0428741610 | 0.62791958 | 0.11350163 |
| sheet_metal | 0.6885049019 | 0.6347933344 | -0.0537115675 | 0.38804003 | 0.12130485 |
| vial | 0.8652134580 | 0.8546957960 | -0.0105176620 | 0.58180005 | 0.44129717 |
| wallplugs | 0.7183877028 | 0.6832474387 | -0.0351402642 | 0.21203278 | 0.03199918 |
| walnuts | 0.7500169234 | 0.7986781817 | +0.0486612584 | 0.66837092 | 0.34011703 |

| Composition | Macro AU-PRO | Macro regular | Macro shift | Macro SegF1 | Macro ClassF1 | Macro normal-image FPR |
|---|---:|---:|---:|---:|---:|---:|
| control | 0.5701726706 | 0.6012213613 | 0.5671843787 | 0.5203591388 | 0.7977754449 | 0.9750000000 |
| bounded | 0.6398199272 | 0.6549682667 | 0.6390253085 | 0.4707729304 | 0.7941803122 | 1.0000000000 |
| max3 | 0.6080317549 | 0.6229034558 | 0.6069359440 | 0.2057456210 | 0.7941803122 | 1.0000000000 |

Primary max3-versus-bounded gate: `{"checks": {"all_categories": true, "control_replay": true, "macro_aupro": false, "regular_shift": false, "worst_category": false}, "macro_deltas": {"all": -0.03178817228431441, "regular": -0.03206481098821967, "shift": -0.03208936450587285}, "means": {"all": {"candidate": 0.6080317549013627, "control": 0.6398199271856772}, "regular": {"candidate": 0.6229034557572363, "control": 0.6549682667454559}, "shift": {"candidate": 0.6069359439630558, "control": 0.6390253084689287}}, "passes_fusion_pilot": false, "per_category_deltas": {"can": -0.025163461411383647, "fabric": -0.10669741360455287, "fruit_jelly": -0.028862106891358708, "rice": -0.04287416097534502, "sheet_metal": -0.05371156754045048, "vial": -0.010517662044582488, "wallplugs": -0.03514026417272864, "walnuts": 0.04866125836588642}}`.
All public data are reused development data. This comparison does not establish an independent confirmation or private leaderboard rank.


## Budget and shutdown

Account3 reconciliation retains every historical reservation, including failed/unmatched calls: $15.3668334028 held, $6 model/pair stage caps plus$1.25 resource/compatibility caps, plus$1 unmetered reserve: $23.6168334028, within the$24 allocation and$25 main guard.
The R10 failure snapshot is already in its combined receipt and is not counted twice. Closed unspent experiment caps are released; reservations are retained.

| Study | Cap USD | Held USD | Completed worker active USD | Failed worker active USD | Unmatched reservations | Zero tasks verified |
|---|---:|---:|---:|---:|---:|---|
| round3-eight-preflight | 0.75 | 0.608799 | 0.055608 | 0.000000 | 1 | True |
| round3-normal-pairs | 0.70 | 0.545859 | 0.072038 | 0.000000 | 0 | True |
| round3-context | 1.60 | 1.493010 | 0.426725 | 0.000000 | 0 | True |
| round3-adapter | 1.60 | 1.286204 | 0.224143 | 0.000000 | 1 | True |
| round3-decoder | 2.10 | 1.203076 | 0.199801 | 0.000000 | 0 | True |
| round3-eight | 14.00 | 13.995048 | 6.069785 | 0.000000 | 1 | True |
| round3-gpu-cost | 0.35 | 0.301054 | 0.063419 | 0.000000 | 0 | True |
| round3-gpu-extension | 0.50 | 0.437284 | 0.101337 | 0.000000 | 0 | True |
| round3-h100-parity | 0.40 | 0.351401 | 0.061573 | 0.000000 | 0 | True |
| round3-max3 | 0.50 | 0.463988 | 0.092828 | 0.000000 | 0 | True |

The completed-worker active estimate across the ten studies is $7.367257; unmatched reservations retain $0.158808. These are not invoices. Worker active estimates exclude controller, startup/build, storage and egress. Unmatched active costs are not assumed zero.
Account-wide closeout snapshots in `studies/modal/round3-account-closeout/` verify zero active MVI tasks on accounts1/3. Their metered workspace gross includes older work and can lag; it is not this round alone.

## Validation and limits

Local Ruff checks pass. Sixteen targeted tests cover streaming moments, PCA/OAS numerical checks, native lattice geometry, fusion gates and budget helpers.
An AST scope check confirms that the two eight-category numerical forks contain only the registered routing/stage changes. A42-slot reservation simulation holds $13.9295426042 under the $14 cap and rejects an extra900s A100 slot.
Cloud checks include gain1 descriptor replay, R3 normal NN replay, full-frame finite maps, normal-only checkpoint selection, matched initialization, frozen CNN/B/F7 map/metric replay and source SHA checks.
All51 registered source checks across10 launches pass. Production source/recipes and the frozen baseline worker remain unchanged. Every study has a completed root-call/source/shutdown receipt.
Single training seed0; reused public development data; no confidence interval for private performance. These results cannot establish a private leaderboard rank or reproduce missing historical v6/LR2 caches.

## Figures

![Paired metrics and normal GPU checks](figures/round3-comparison.png)

![Binary-mask quality tradeoff](figures/round3-mask-tradeoff.png)
