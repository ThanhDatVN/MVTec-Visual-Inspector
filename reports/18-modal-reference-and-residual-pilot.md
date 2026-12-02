# Released SuperADD reference and residual feature pilot

Run started: 2026-12-02, Asia/Saigon. Completed: 2026-12-03, Asia/Saigon. Development data only.

Matched four-category result: **SegF1 0.6149 -> 0.6356**; **ClassF1 0.8419 -> 0.8787**; continuous-map files are byte identical.
This clears the development mask-screen thresholds, with a walnut SegF1 regression and 35/35 vial normals still rejected.
It does not establish an eight-category improvement or a leaderboard rank. The compressed residual pilots are negative.

R1 evaluates published SuperADD banks on all public images using the project evaluator.
R2-lite trains a compressed INP reconstruction and compares a full-residual CNN mask head with a scalar-residual logistic control.
These stages do not submit to the private benchmark, establish a leaderboard rank, or promote a production recipe.

| Stage | Account | Status | Phase |
|---|---:|---|---|
| reference | 1 | completed | reference_results |
| reference-screen | 1 | completed | reference_results |
| mask-composition | 1 | completed | mask_composition_results |
| residual | 2 | completed | residual_pilot_results |
| residual-shared | 2 | completed | residual_pilot_results |
| context-audit | 2 | completed | context_audit_results |

## Frozen scope

R1 protocol: `configs/experiments/modal/released-superadd-v1.json`, commit `f73372b`.
R2-lite protocol and implementation: `configs/experiments/modal/residual-lite-pilot-v1.json`, commit `6d7b06e`.
After the first negative residual results, the second and final compression configuration was registered
with one shared projection across layers: `residual-lite-shared-pilot-v1.json`, commit `2c3b7a4`.
This is a post-result architectural hypothesis, not a repair established by the first results.
Published masks were prospectively extended to sheet_metal and walnuts under
`released-superadd-mask-screen-v1.json`, commit `047907f`, after observing fruit_jelly/vial.
No threshold, morphology or per-category model choice changes in that extension.
The fixed-map, mask-only composition was registered in `released-mask-composition-v1.json`, commit `75ffc8a`.
Frozen-weight inference-context diagnostics were registered in `residual-context-audit-v1.json`, commit `d38bbcf`.
The original R1b attempt stopped before scoring because sheet_metal/walnuts caches carry a historical worker hash.
The recovery resolves each exact recorded identity, checks manifest content, current model implementation/recipes
and the original scored receipt, then checks map checksums before composition. No baseline is refitted.
Original failure statuses are retained in `round2/recovery-before-resume.json`; retry reservations remain charged in full.
The bounded composition controller later exhausted its wait window before walnuts finished.
That pre-evaluation timeout is archived in `composition-wait-recovery.json`; the same CPU comparison was resumed
after reference completion, within its original 0.1 USD cap. Model outputs and thresholds did not change.
Modal then reported CPU-worker preemption. The automatic restart completed before an attempted stop, so no extra run
or cap increase was needed (`composition-preemption-recovery.json`). The final successful attempt lasted 326.15 seconds.
Future worker source now checkpoints completed categories with output checksums, reuses an already completed result,
and reserves each worker entry to account for automatic restarts. Those operational changes were unit-tested locally;
they were not used to generate these recorded measurements. The result retains its actual pre-hardening script SHA.
The future CPU preparer explicitly writes the pinned HF refs/main entry; the active account-2 run received
that same commit-only reference metadata through a volume upload before extraction. Model weights did not change.

Historical M02 rice reproduction remains failed. These stages are separate development comparisons.

## R1 source and checkpoint audit

SuperADD source: `LukasRoom/SuperADD@44cf25144442fbbc1334ea59d1632327a4376d1a`.
Meta DINOv3 source: `facebookresearch/dinov3@6876159a11b4df116f30f667f8c9888617df0751`.
Code archives are checksum pinned; source and licenses stay in ignored artifacts and the private Modal image.
Released bank NPZ and JSON files are downloaded on CPU and hashed before GPU inference.
These are the authors released banks, not a refit; their exact original training-image manifest is not supplied.
The backbone loader reconstructs Meta-format inference parameters from the existing M01 timm safetensors.
It restores omitted zero QKV biases, unused mask tokens and deterministic RoPE/bias-mask buffers, with a strict state load.
This is not a byte-for-byte copy of the original gated Meta checkpoint. Official tiling, distance scoring,
published thresholds and morphology run unchanged; only checkpoint loading is adapted.

Float32 validation feature parity: **True**, maximum relative RMS **3.5080436e-06**
over three normal images and four blocks. Gate fixed before test inference: relative RMS <= 0.0001.

The official code applies brightness scaling/clipping to RGB before normalization, as this project does.
The earlier paper-based before/after-normalization hypothesis is therefore not supported by the released code.
Important actual differences include probabilistic iterative bank subsampling, tile geometry, precision, and morphology kernels.
The upstream example skips normal images by default and prints partial pixel ROC AUC; this experiment includes every normal
image and uses native pooled SegF1 and AU-PRO@0.05. Upstream printed AU is not relabelled as AU-PRO.

## R1 public measurements

| Category | Method | SegF1 all | AU-PRO all | Normal image FPR | TP / FP / FN / TN images |
|---|---|---:|---:|---:|---|
| fruit_jelly | historical v5 public context | 0.5466 | 0.5574 | 100.0% | see historical metadata |
| fruit_jelly | released SuperADD | 0.5501 | 0.4259 | 20.0% | 48 / 4 / 12 / 16 |
| vial | historical v5 public context | 0.5969 | 0.8568 | 100.0% | see historical metadata |
| vial | released SuperADD | 0.6440 | 0.8630 | 100.0% | 105 / 35 / 0 / 0 |
| sheet_metal | historical v5 public context | 0.5504 | 0.5730 | 70.8% | see historical metadata |
| sheet_metal | released SuperADD | 0.5974 | 0.6043 | 0.0% | 83 / 0 / 7 / 24 |
| walnuts | historical v5 public context | 0.7638 | 0.6469 | 51.7% | see historical metadata |
| walnuts | released SuperADD | 0.7509 | 0.6870 | 20.0% | 74 / 12 / 16 / 48 |

Four-category SegF1 mean: published masks 0.6356, historical v5 context 0.6144; delta +0.0212.

Historical v5 rows use the original full-rule CSV; they are context, not a paired bank-construction ablation.
The full receipts report regular/shift/all separately. A changed operating point can trade recall for false alarms.

## Matched mask-only composition

This follow-up uses the same frozen M02 DINO/WRN P95 maximum maps for both outputs.
The control uses the frozen v5 mask rule; the candidate uses every published SuperADD mask unchanged.
Both map NPZ and prediction JSON files are copied and SHA-256 checked for byte identity.
Control masks use the unquantized fused inputs; stored component maps retain the existing M02 float16 approximation.
This is a matched mask-supply comparison against an M02 v5-style control, not historical v6 learned-map reproduction.

| Category | Subset | Control SegF1 | Published-mask SegF1 | Delta | Shared AU-PRO | Normal FPR control / candidate |
|---|---|---:|---:|---:|---:|---|
| fruit_jelly | all | 0.5472 | 0.5501 | +0.0029 | 0.5574 | 100.0% / 20.0% |
| fruit_jelly | regular | 0.5746 | 0.5593 | -0.0153 | 0.5532 | 100.0% / 0.0% |
| fruit_jelly | shift | 0.5386 | 0.5472 | +0.0085 | 0.5583 | 100.0% / 26.7% |
| vial | all | 0.5978 | 0.6440 | +0.0462 | 0.8569 | 100.0% / 100.0% |
| vial | regular | 0.6169 | 0.6569 | +0.0399 | 0.8607 | 100.0% / 100.0% |
| vial | shift | 0.5946 | 0.6419 | +0.0473 | 0.8561 | 100.0% / 100.0% |
| sheet_metal | all | 0.5510 | 0.5974 | +0.0464 | 0.5727 | 70.8% / 0.0% |
| sheet_metal | regular | 0.5175 | 0.5270 | +0.0094 | 0.5862 | 75.0% / 0.0% |
| sheet_metal | shift | 0.5578 | 0.6119 | +0.0540 | 0.5702 | 70.0% / 0.0% |
| walnuts | all | 0.7637 | 0.7509 | -0.0127 | 0.6472 | 51.7% / 20.0% |
| walnuts | regular | 0.7678 | 0.7629 | -0.0050 | 0.6947 | 30.0% / 0.0% |
| walnuts | shift | 0.7628 | 0.7486 | -0.0142 | 0.6383 | 56.0% / 24.0% |

Matched four-category mean mask delta: **+0.0207**; worst category delta **-0.0127**.
Continuous-map file byte-identity checks: **True**. Category-specific switching was not tried.

| Category | Control ClassF1 | Candidate ClassF1 | Delta | Candidate image TP / FP / FN / TN |
|---|---:|---:|---:|---|
| fruit_jelly | 0.8571 | 0.8571 | +0.0000 | 48 / 4 / 12 / 16 |
| vial | 0.8571 | 0.8571 | +0.0000 | 105 / 35 / 0 / 0 |
| sheet_metal | 0.9137 | 0.9595 | +0.0458 | 83 / 0 / 7 / 24 |
| walnuts | 0.7396 | 0.8409 | +0.1013 | 74 / 12 / 16 / 48 |

Image decisions here follow nonempty binary masks, as in the benchmark export.
The SegF1/map development-screen rule does not by itself protect ClassF1 or guarantee a low normal-image false-alarm rate.

## R2 compressed feature architecture

Each category selects 96 training-normal originals by stable ID hash, with 20% held out by original ID.
All three stable-v2 derivatives of one original remain in its partition. The generator is unchanged to isolate architecture.
Frozen H+ features from blocks 7/15/23/31 are projected to 128 channels per block using fixed Gaussian matrices.
The cache contains feature vectors, unlike the previous five-distance-map pilot. Every shard has a checksum.
Normal-only reconstruction uses six prototypes, one aggregation block and two decoder blocks at dimension 128.
These attention components are imported from pinned ISVL code; this smaller configuration is not full ISVL++.
Checkpoint selection uses only original-image-separated normal holdout. Reconstruction is frozen before mask-head training.
The candidate receives 258 residual channels (two 128-channel absolute differences plus two cosine maps);
the control receives four scalar summaries. Both use identical crop sequences, weighted BCE + Dice,
800 optimizer steps and synthetic-holdout checkpoint selection. A fixed 101-point synthetic threshold search
sets the primary mask threshold. No test-selected threshold or morphology is added.
All fitted parameters and thresholds are saved before the trainer opens test feature shards.

## R2 public measurements

| Projection | Category | Head | Primary mask SegF1 all | AU-PRO all | Mask normal FPR | Frozen synthetic threshold |
|---|---|---|---:|---:|---:|---:|
| independent | fruit_jelly | residual_lr | 0.0478 | 0.0653 | 100.0% | 0.60 |
| independent | fruit_jelly | residual_cnn | 0.0462 | 0.0697 | 100.0% | 0.85 |
| independent | vial | residual_lr | 0.0422 | 0.0001 | 100.0% | 0.57 |
| independent | vial | residual_cnn | 0.0631 | 0.0858 | 100.0% | 0.54 |
| shared | fruit_jelly | residual_lr | 0.0760 | 0.0862 | 100.0% | 0.71 |
| shared | fruit_jelly | residual_cnn | 0.0769 | 0.1257 | 100.0% | 0.82 |
| shared | vial | residual_lr | 0.0751 | 0.0244 | 100.0% | 0.54 |
| shared | vial | residual_cnn | 0.0220 | 0.0266 | 100.0% | 0.75 |

Paired CNN-minus-logistic deltas:

| Projection | Category | SegF1 delta | AU-PRO delta |
|---|---|---:|---:|
| independent | fruit_jelly | -0.0017 | +0.0044 |
| independent | vial | +0.0209 | +0.0858 |
| shared | fruit_jelly | +0.0008 | +0.0395 |
| shared | vial | -0.0531 | +0.0023 |

The first independent-projection configuration is a negative result: both heads are far below the established public controls.
Averaging independently projected layers can destroy shared channel coordinates before reconstruction.
The shared-projection ablation tests that hypothesis with unchanged image selection, seeds, generator and training schedules.
A training-only projection audit confirms identical image IDs, native sizes and masks, identical first-layer projections
and changed later-layer projections for one normal and its synthetic derivative (`projection-audit.json`).
Failure of these compressed models would not establish failure of full-dimensional INP-Former or ISVL++.

## Frozen-weight inference-context audit

The original pilot trained on 16x16-token crops and evaluated the full grid. Prototype attention and GroupNorm
depend on spatial context, so this changes the input distribution at inference. Original negative measurements remain above.
This diagnostic reloads the exact saved reconstruction/head weights and normalization statistics, with zero training steps.
Before tiled test inference, both heads must replay one stored normal-validation map within maximum float16 error 0.0005.
Only after that gate, fixed 16-token windows with four-token overlap are stitched by central ownership.
Synthetic-holdout mask thresholds remain unchanged. Image-score calibration follows the same normal-validation policy.
The protocol was registered after the independent-projection result; it is an implementation diagnostic, not independent confirmation.

| Projection | Category | Head | Full-grid SegF1 | Fixed-context SegF1 | Fixed-context AU-PRO | Replay max error | Normal FPR |
|---|---|---|---:|---:|---:|---:|---:|
| independent | fruit_jelly | residual_lr | 0.0478 | 0.0557 | 0.3900 | 0 | 100.0% |
| independent | fruit_jelly | residual_cnn | 0.0462 | 0.0021 | 0.1832 | 0 | 5.0% |
| independent | vial | residual_lr | 0.0422 | 0.1717 | 0.3749 | 0 | 100.0% |
| independent | vial | residual_cnn | 0.0631 | 0.1339 | 0.4735 | 0 | 82.9% |
| shared | fruit_jelly | residual_lr | 0.0760 | 0.1466 | 0.4302 | 0 | 100.0% |
| shared | fruit_jelly | residual_cnn | 0.0769 | 0.0917 | 0.3784 | 0 | 25.0% |
| shared | vial | residual_lr | 0.0751 | 0.2800 | 0.6394 | 0 | 100.0% |
| shared | vial | residual_cnn | 0.0220 | 0.0639 | 0.1849 | 0 | 100.0% |

All eight frozen-head normal-validation replays are float16 byte equal: **True**.
Matching crop context materially changes ranking and masks, so the original full-grid measurements do not isolate architecture.
The completed context rows above are the corrected-context diagnostic, with thresholds still fixed on synthetic holdout.

## Decision and next bounded work

The mask-only comparison passes the inherited four-category development-screen thresholds: **True**.
Establishing a general improvement still requires evaluation beyond these four already-used categories and independent confirmation.
No category-specific expert selection, private benchmark submission or production recipe change was made.
Stop further training sweeps of these two 128-dimensional compression configurations.
Their limited normal subset, projection and compact decoder do not test the full ISVL++/INP architecture.
A future reconstruction pilot must keep training/inference context aligned from the outset.
The native-resolution CNN branch and a full-dimensional reconstruction remain unimplemented proposals, not completed experiments.

The next mask measurement should apply this same policy to all eight categories, preserving the continuous-map control.
Register image-level safeguards and paired uncertainty before that extension; the four-category mean alone is insufficient.
That extension is planned here, not launched or counted as validation.


This pilot omits the proposed native CNN branch and uses projected features, a small normal subset and one seed.
The calibrated image-score operating point is reported separately from image decisions derived from nonempty masks.
Small validation sets still cannot establish a 1% image false-positive guarantee; inspect effective_fpr and target_met.

## Cost and verification

Recorded timeout-based call reservations: **10.807 USD** across both accounts; combined ceiling **20.6 USD** (7 reference, 0.1 composition, 12 compression, 1.5 context audit).
Estimated completed active compute from measured durations: **2.964 USD**.
These are not invoices. Active estimates omit image builds, startup/idle, unmeasured failed/preempted work, storage and egress.
Completed-call durations include the CPU/RAM/GPU allocation of that stage; CPU evaluation inside a GPU worker is charged as such.
Failed or unfinished reservations remain at their full envelope. Raw ledger snapshots accompany this report.
Local account-budget/selection/cache-isolation/license, tiled-coverage and checkpoint-integrity checks: 15 passed. Runtime smoke uses artificial features only;
its metrics are not accuracy evidence. Real checkpoint parity is the R1 validation gate above.

Final SDK app snapshots report **0 active tasks** for this round across both workspaces.

| Workspace | Snapshot UTC | Monthly gross metered USD | Net billed USD |
|---|---|---:|---:|
| 1 | 2026-12-02T17:30:55.612773+00:00 | 6.8690 | 0.0000 |
| 2 | 2026-12-02T17:30:55.891076+00:00 | 2.0389 | 0.0000 |

SDK billing is workspace-wide for the current month, includes earlier work and may lag these jobs.
It is not an experiment-specific bill or a live credit-balance guarantee.
