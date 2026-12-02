# Matched A10 fusion-head pilot

Date: 2026-12-02. Category: fruit_jelly; seed 0.

Two predeclared candidates use the same cross-fitted DINOv3/WRN feature cache and a freshly trained LR2 control.
CNN5 receives four DINO block maps and WRN; CNN2 receives the DINO mean and WRN.
The architecture and input representation change together in the CNN5 comparison.

M02 historical comparison remains failed on rice. This independent pilot does not claim historical v6 reproduction.
Fruit_jelly passed the component comparison. The separate rice A10 refit reproduced its bank and 12 stored validation maps exactly.

Protocol files: `matched-head-pilot-v1.json` and `matched-head-cnn2-pilot-v1.json` under `configs/experiments/modal/`.
Both candidates were declared before the first real head metrics were observed.

Cache status: **cache_ready**; phase `full`.

| Candidate | Controller status | Phase |
|---|---|---|
| cnn5 | completed | pilot_results |
| cnn2 | completed | pilot_results |

## Isolation and selection

Banks fit the opposite M00 normal-training fold; each head image is absent from its own bank.
Stable-v2 generates three synthetic variants per normal. Synthetic train/holdout are split by original image ID.
Both heads receive the same deterministic crop sequence. Max 400 optimizer steps; checkpoints are selected
only by weighted BCE on frozen synthetic-holdout crops. Test features/labels are loaded after saving the fitted heads.
Application uses the full-bank A10 DINO checkpoint and WRN maps, with full normal-validation normalization.

## Development measurements

| Trial | Head | AU-PRO@0.05 | SegF1 normal-3sigma | SegF1 synthetic threshold | Image AUROC | FPR | Recall |
|---|---|---:|---:|---:|---:|---:|---:|
| cnn5 | lr2 | 0.5218 | 0.4550 | 0.5440 | 0.9250 | 0.0% | 35.0% |
| cnn5 | cnn5 | 0.5725 | 0.2935 | 0.4494 | 0.9333 | 0.0% | 33.3% |
| cnn2 | lr2 | 0.5218 | 0.4550 | 0.5440 | 0.9250 | 0.0% | 35.0% |
| cnn2 | cnn2 | 0.5593 | 0.3896 | 0.5343 | 0.9325 | 0.0% | 45.0% |

Byte-identical LR2 control checkpoints across trials: **True**.
The requested 1% image calibration target is limited by the number of normal validation images;
the full result records effective_fpr, target_met and FP/TN/TP/FN. Observed FPR is not a 1% guarantee.

## Pilot decision

Both CNNs improve AU-PRO versus LR2, but both fail the standalone normal-3sigma mask safeguard:
cnn5 delta -0.1615, cnn2 delta -0.0654.
Both also lose F1 under the frozen synthetic-holdout threshold. Do not adopt either CNN as the mask generator.
More true-positive pixels are accompanied by more false-positive pixels; lower synthetic BCE did not ensure real-mask F1.
The two-configuration standalone head pilot is closed with this negative result; no test-driven threshold sweep follows.

## Existing v6 composition: post-pilot CPU follow-up

This analysis was registered **after observing the standalone pilot results**, in
`head-hybrid-followup-v1.json` (commit `6e99c13`). It is not a preregistered pilot success.
The existing `server_export_v6_hybrid.py` already copies v5 masks unchanged and uses the learned head only for maps.
No head was refitted and no threshold or morphology was selected here. The frozen v5 recipe supplies
component validation P95 normalization, maximum fusion, fused validation P95 x 1.3, and MaskRule with mark 0.9.
AU-PRO below uses native float16 maps, matching the export storage precision.

| Map source | AU-PRO all | AU-PRO regular | AU-PRO shift | SegF1 all, copied masks | ClassF1 all, copied masks |
|---|---:|---:|---:|---:|---:|
| max-rule | 0.5574 | 0.5532 | 0.5583 | 0.5472 | 0.8571 |
| lr2 | 0.5218 | 0.5200 | 0.5225 | 0.5472 | 0.8571 |
| cnn5 | 0.5725 | 0.5703 | 0.5735 | 0.5472 | 0.8571 |
| cnn2 | 0.5593 | 0.5560 | 0.5601 | 0.5472 | 0.8571 |

CNN5 delta AU-PRO: +0.0507 versus matched LR2, +0.0151 versus max-rule.
Every exported mask was copied byte-for-byte: **True** (80 images, four outputs).
These are masks reconstructed from stored M02 A10 float16 raw predictions using the frozen v5 policy;
the SHA check compares copies within this follow-up, not the historical private-submission mask files.
Unchanged mask F1 follows from identical masks; it is not a learned segmentation improvement.
**The frozen mask policy rejects 20/20 normal images (FPR 100%) and 60/60 anomalous images in this category.**
Its ClassF1 of 0.8571 therefore does not establish useful normal-image rejection.
This mask-derived image decision differs from the calibrated head-score OP in the table above.
The latter has only 37 calibration normals: requested FPR 1%, effective bound 2.63%, target_met=false.
CNN5 is a map-only development lead. Four-category screening has not been run; no full-system improvement is established.

## Cost and limits

Reserved call envelopes: 2.267 USD. Estimated completed active compute: 0.716 USD.
Combined pilot ceiling: 2.5 USD (2 USD cache plus 0.5 USD head/runtime checks, account 1).
Active estimates exclude startup, idle, storage and unrecorded failed calls. Controller reservations remain conservative.
Data, maps, learned weights and fitted banks stay in private Modal volumes; only metadata is committed.

One already-used development category and one seed do not establish an accuracy improvement.
Four-category screening, additional seeds and new confirmation are still required before promotion.
