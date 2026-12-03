# Frozen fusion source contributions

Completed **3 December 2026**, Asia/Saigon. **Retain DINO in the next matched control.** On the two-category development set, DINO improves CNN-alone macro AU-PRO@0.05 by **0.10752**, while the PCA replacement is **0.04388 below CNN alone**. This analysis supports testing a different normal model before another fusion recipe.

## Paired map results

| Category | CNN alone | CNN plus DINO max | CNN plus PCA max |
|---|---:|---:|---:|
| sheet_metal | 0.554306 | 0.621100 | 0.532520 |
| wallplugs | 0.472047 | 0.620293 | 0.406064 |
| Macro | **0.513177** | **0.620696** | **0.469292** |

| Subset macro | CNN alone | CNN plus DINO | CNN plus PCA |
|---|---:|---:|---:|
| regular | 0.591299 | 0.683548 | 0.620961 |
| shift | 0.506197 | 0.616189 | 0.456440 |

The CNN+DINO benefit over CNN alone is positive in both categories and both capture subsets. PCA is not uniformly unhelpful: on regular sheet_metal captures, CNN+PCA reaches 0.657619 versus CNN+DINO 0.644658, but its shift result drops to 0.520475 versus 0.616091. These reused public slices do not authorize a capture-specific routing rule selected after seeing the results.

The CPU worker reopened float32 quarter-map artifacts for all **264 image pairs**, checked SHA/key markers and manifest GT hashes, and reconstructed native maps with the same interpolation as R6. It used 512 thresholds, seed 0 and the same 2M negative sampling budget. All **12** control/candidate category/subset replay differences are **exactly zero**. CNN alone is the newly measured ablation; the other columns replay already observed results. This remains an exploratory diagnostic, not a v6 reproduction or independent confirmation.

## Fixed score contribution accounting

The diagnostic threshold **1.0** was registered before CNN-alone scoring. Each count below measures pixels promoted beyond CNN by the named source. Counts use all native pixels rather than the negative sample used by AU-PRO.

| Category and extra source | Additional true-positive pixels | Additional false-positive pixels |
|---|---:|---:|
| sheet_metal DINO | 1,078,352 | 29,584,749 |
| sheet_metal PCA | 1,045,236 | 43,508,720 |
| wallplugs DINO | 616,311 | 61,690,533 |
| wallplugs PCA | 604,791 | 92,671,759 |

At this one fixed score, PCA adds approximately **47%** and **50%** more false-positive pixels than DINO, while adding fewer true-positive pixels. Replacing DINO also loses some detections: control-only versus replacement-only true-positive pixels are **34,849 versus 1,733** on sheet_metal and **21,691 versus 10,171** on wallplugs.

This score is not an operating threshold recommendation. Pooled FPR at score 1 is **11.35%/14.10%** for control/replacement on sheet_metal, and **21.18%/25.30%** on wallplugs. These lie beyond AU-PRO's 5% integration limit, so the counts describe source behavior but do not establish the cause of the AU-PRO regression. Pixel counts also weight large regions more strongly than PRO does. No mask artifact or new mask metric was produced.

## Next architecture decision

The concrete proposal is [local normal modeling with calibrated fusion](../docs/20-local-model-fusion-plan.md): first fit a new scorer on cached native CNN descriptors, evaluate it alone against matched KNN/global-PCA controls, then test one bounded contribution while retaining the useful DINO signal. A normal-tail calibration ablation must have its own identically calibrated control.

A source-role audit also finds **16 of 32 head-training originals overlap the R3 CNN bank**, in each category. Reusing those caches in a new learned fusion would introduce self-matching bias. The preceding R4 experiment did not use that CNN bank; this is a constraint on the proposed combination. A new head must exclude its fitting originals from all supplier banks, including DINO, or use common original-level folds.

## Resources and receipts

The registered cap was **0.25 USD**; held reservation **0.081943 USD**. One completed CPU attempt took **393.085 seconds**, estimated active compute **0.034635 USD** at live SDK rates. This estimate excludes startup, build, storage and egress and is not an invoice. No GPU, optimizer or private-submission call was made.

The root call completed and its explicitly identified app shutdown was verified with **zero active tasks**. Source hashes remained unchanged. Local audit checks source/receipt consistency, paired identities, exact replay and all TP/FP partition identities; binary source and GT checks ran in the remote worker. Local targeted checks, including the two new accounting tests and the PRO evaluator tests: **17 passed**; Ruff passed.

Data: [result](studies/modal/fusion-source-diagnostic/result.json), [artifact audit](studies/modal/fusion-source-diagnostic/artifact-audit.json), [normal roles](studies/modal/fusion-source-diagnostic/normal-role-audit.json), [budget](studies/modal/fusion-source-diagnostic/budget-ledger.json), [shutdown and billing](studies/modal/fusion-source-diagnostic/final-billing-and-apps.json). Protocol: [fixed diagnostic contract](../configs/experiments/modal/fusion-contributions-v1.json).
