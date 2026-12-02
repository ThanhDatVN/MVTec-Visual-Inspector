# Eight-category unchanged-mask screen

Registered: 2026-12-03, Asia/Saigon. Development evidence.

Eight-category matched macro **SegF1 0.6094 -> 0.6073**; **ClassF1 0.8052 -> 0.7770**.
Registered development-screen verdict: **FAIL**.
Failed safeguards: macro_segf1, worst_category_segf1, macro_classf1, worst_category_classf1, shift_segf1, paired_object_ci.

Published SuperADD masks are applied to every category using the same released procedure.
M02/v5-style continuous maps remain byte identical between control and candidate. This does not reproduce historical v6.
The historical rice reproduction gate remains failed. No threshold, expert, morphology or synthetic model is selected on these results.

Global status: **completed**, phase `eight_category_development_result`.

| New category | Status | Phase |
|---|---|---|
| can | completed | matched_masks |
| fabric | completed | matched_masks |
| rice | completed | matched_masks |
| wallplugs | completed | matched_masks |

## Scope and provenance

Frozen protocol: `configs/experiments/modal/released-superadd-full-mask-screen-v1.json`, commit `aa734e5`.
Four-category pilot SegF1 0.6149 -> 0.6356 and ClassF1 0.8419 -> 0.8787 were known before registration.
The additional four candidate-mask measurements were unread. All eight public categories have prior development history;
this extension and its confidence intervals are not independent confirmation.
The same source archives, adapted Meta checkpoint and published bank thresholds as report 18 are used.
Only four additional banks are downloaded; existing public data, old masks and M02 predictions are reused.
Validation-only float32 feature parity must pass before any new test inference.
Input-identified image checkpoints preserve map/mask arrays without changing arithmetic.
CPU category checkpoints verify output checksums before reuse. Separate lane ledgers prevent cross-category reservation races.
Original frozen payload identity is retained on an operational resume; execution source hashes are recorded separately.
The first controller could not see a child-written parity receipt. It stopped before candidate test inference.
Explicit reloads were added at cross-container handoffs, and the same persisted banks/receipts were reused.
See [Modal Volume commit/reload semantics](https://modal.com/docs/guide/volumes#volume-commits-and-reloads)
and `mount-synchronization-recovery.json` for the operational recovery; model choices were unchanged.

Normal-validation parity gate: **True**, maximum relative RMS **3.7062036e-06** (limit 0.0001).

A resumed rice controller was preempted and its sticky resume flag discarded an active child-call ID.
This issued a redundant GPU call: original inference 1015.29 s, checkpoint-assisted additional call 132.08 s.
All **167 validation/test mask PNG hashes match exactly** between calls: **True**.
Both reservations and measured calls remain counted; no numerical result was selected between repeats.
Commit `fab8bf3` fixes the future controller to discard old calls only after an explicit failed-state resume.
That operational source fix was unit-tested locally; the running experiment kept its recorded execution revision.

## Matched public results

| Category | Control SegF1 | Published-mask SegF1 | Delta | Control ClassF1 | Candidate ClassF1 | Normal FPR control / candidate |
|---|---:|---:|---:|---:|---:|---|
| can | 0.0001 | 0.0000 | -0.0001 | 0.7143 | 0.5488 | 100.0% / 40.3% |
| fabric | 0.9500 | 0.9361 | -0.0139 | 0.7532 | 0.7222 | 9.1% / 3.0% |
| fruit_jelly | 0.5472 | 0.5501 | +0.0029 | 0.8571 | 0.8571 | 100.0% / 20.0% |
| rice | 0.7230 | 0.7309 | +0.0078 | 0.8506 | 0.7114 | 23.8% / 14.3% |
| sheet_metal | 0.5510 | 0.5974 | +0.0464 | 0.9137 | 0.9595 | 70.8% / 0.0% |
| vial | 0.5978 | 0.6440 | +0.0462 | 0.8571 | 0.8571 | 100.0% / 100.0% |
| wallplugs | 0.7426 | 0.6493 | -0.0933 | 0.7558 | 0.7188 | 75.0% / 55.0% |
| walnuts | 0.7637 | 0.7509 | -0.0127 | 0.7396 | 0.8409 | 51.7% / 20.0% |

| Subset | Control macro SegF1 | Candidate macro SegF1 | Delta | Control macro AU-PRO | Candidate macro AU-PRO |
|---|---:|---:|---:|---:|---:|
| all | 0.6094 | 0.6073 | -0.0021 | 0.5551 | 0.5551 |
| regular | 0.6175 | 0.6236 | +0.0061 | 0.5672 | 0.5672 |
| shift | 0.6077 | 0.6050 | -0.0027 | 0.5538 | 0.5538 |

Eight-category macro SegF1 delta: **-0.0021**; object-paired 95% interval **[-0.0306, +0.0202]**.
Additional-four-only mean SegF1 delta: **-0.0249** (descriptive).
Macro ClassF1 delta: **-0.0282**.
Pooled normal false positives: **236 -> 121**.

## Frozen safeguards

| Check | Pass |
|---|---|
| all_eight_categories | True |
| macro_segf1 | False |
| worst_category_segf1 | False |
| macro_classf1 | False |
| worst_category_classf1 | False |
| pooled_normal_false_positives | True |
| worst_category_normal_fpr | True |
| regular_segf1 | True |
| shift_segf1 | False |
| continuous_maps | True |
| paired_object_ci | False |

Combined development-screen verdict: **FAIL**.
All preregistered safeguards must pass together. A favorable macro mean does not override a category regression.

Per-image pixel/image counts are recomputed from saved native masks and checked against category totals.
Candidate native masks must equal independently saved released masks pixelwise, with image IDs aligned.
Bootstrap resamples normal and anomalous original objects separately within each category, preserving every capture.
There are 10,000 paired resamples, seed 20261203; category intervals are descriptive, not a selection rule.
The method was selected using the earlier pilot, so these intervals do not remove development-selection optimism.
No private submission, production promotion or verified leaderboard rank follows from this screen.

Decision: do not replace the global mask policy with the released-mask procedure.
The earlier four-category gain did not extend to the additional four categories.
Do not keep only the winning categories. The next architectural pilot is a matched native-resolution CNN branch,
with image selection, bank size and evaluation fixed before reading its test metrics.

## Cost and checks

New compute ceiling: **8.00 USD**; recorded timeout reservations: **5.050 USD**.
Measured completed active compute: **1.862 USD**; measured failed active compute: **0.000 USD**.
These are not invoices. Startup, storage, egress and preempted work without a completion receipt are excluded from active estimates.
Reservations for failed or unfinished entries remain held. Controllers are budgeted by timeout; measured worker durations are reported separately.
Local bootstrap/capture-grouping/checkpoint/budget/license/resume checks: 21 passed. Local Windows Torch is unavailable;
real backbone execution and checkpoint parity run in the pinned Modal Linux image.
