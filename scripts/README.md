# Scripts

## Scored ungated results

`server_results_report.py` builds the latest six-section visual report, editable DOCX,
standalone HTML dashboard and metric-only PNG/SVG figures. It reads the owner's screenshot
transcription and historical CSV, verifies all six means against an exact method/project
match in a SHA-pinned public leaderboard snapshot, and saves aggregate rank distributions.
It never reads category-level private feedback or dataset pixels. On this Windows workspace,
document-only dependencies are isolated under `artifacts/runtime/report-deps`; the normal
research Python runtime runs the builder without changing model dependencies.
The committed aggregate distributions and `public-api-crosscheck.json` support rebuilding
without the locally retained raw API response. Document rendering uses the verified official
LibreOffice administrative image in the ignored runtime directory, with a separate profile.

## Current trial handoff and source publication

The [ready ungated trial](../reports/55-ungated-trial-submission.md) uses the frozen R72
CPU export and qualified seed0 composition. `finalize_ungated_handoff.py` requires the
complete local/cloud readback and closed candidate-family results, rehashes the archive,
then writes upload notes, checksums and the readiness report. It does not submit to MVTec.

`audit_research_publication.py` scans tracked files and new Git history for credentials,
and verifies the byte bindings of frozen source and metadata. Its default output is the
publication receipt; `--output artifacts/git-publication/<commit>-audit.json` keeps an
audit for the final pinned commit without modifying tracked files.
`publish_hf_research_backup.py` uploads the audited Git bundle to the owner's private HF
backup; `verify_hf_research_backup.py` downloads that exact revision and tests a real restore.
Dataset pixels, checkpoints and prediction archives are excluded from the source backup.

`push_pinned_after_login.py --commit <40-character-sha> --check` validates the ready
snapshot and its audit without network writes. An optional bounded Windows waiter can
wait for the already-open Git login process, then push only that audited commit to
`research/modal-improvements-20261202` on the configured user repository and verify the
remote SHA. It uses no force push or authentication automation. Its ignored receipt is
`artifacts/git-publication/queued-push.json`; a waiting receipt does not mean publication
has succeeded. Stop the helper if the owner cancels the push.

## Normal-tail calibration after R47

`modal_round15_calibration.py` runs the R48 CPU-only supplier × mapping factorial on verified
PCA/mining caches. It defaults to dry-run and requires a committed protocol for execution.
Normal-only native histograms lock P95/P99 for both categories before public access; both
historical F7 controls must replay before scoring the two tail arms. The 0.50 USD account3
envelope includes all worker timeout slots and controller reserve, with no retries.
See [the fixed protocol](../docs/23-calibration-and-category-expansion.md) for contrasts and gates.
`modal_tail_calibration.py` provides torch-free numerical helpers; `report_round15.py --closeout`
verifies owned-app shutdown, and `report_round15.py` recomputes the gates from collected receipts.
Use `modal_round3_collect.py --study round15-tail-calibration --final --app-id <observed-owned-id>`
only after the root finishes. Arrays and dataset bytes stay on private volumes.

## Script register

Study, analysis and export scripts. The reusable code lives in `src/inspector/`: models, metrics,
data, post-processing and the shared runner. These scripts call it and write their outputs under
`reports/studies/`.

**Naming:** `<stage>_<experiment>_<topic>.py`, so a directory listing follows the project.

| prefix | stage | report |
|---|---|---|
| `data_` | acquisition and audits | 03 |
| `visa_` | VisA development and confirmation (E03b–E12, K1) | 04–09 |
| `ad2_` | MVTec AD 2 development (E13–E23, open problems B3, R2, R4, R10) | 11–13 |
| `server_` | MVTec's server: proxy, expectation, export of the submissions (S1, S2) | 12–13 |
| `deploy_` | serving benchmark | 00 §5.6 |
| `report_` | figures and generated notebooks | 00 |

Run the scripts from the repository root, inside the project's virtual environment. Each script's
docstring gives its command line. Scripts that read a dataset expect it under `data/raw/`. Those
marked *stored* work from saved predictions in `reports/runs/` and refit nothing. The AD 2 scripts
import each other (for example `ad2_e23_fusion_head` imports `ad2_e21_mask_rules`), which is why
the folder stays flat.

## Data acquisition and audits

| script | purpose | former name |
|---|---|---|
| `data_fetch_mvtec_ad2.py` | Download MVTec AD 2 one category at a time, verify it, write a SHA-256 manifest | `fetch_mvtec_ad2.py` |
| `data_fetch_mpdd.py` | Download and verify MPDD (optionally zip it for Kaggle) | `fetch_mpdd.py` |
| `data_near_duplicate_audit.py` | A4: near-duplicate captures across splits (leakage rule L6) | `near_duplicate_audit.py` |

## VisA: development, robustness, confirmation

| script | experiment | former name |
|---|---|---|
| `visa_e03b_crossfit_calibration.py` | E03b: does a larger calibration pool repair the conformal threshold? *(stored)* | `crossfit_calibration.py` |
| `visa_e05_smoothing.py` | E05: how much the map smoothing decides the localization numbers *(stored)* | `smoothing_study.py` |
| `visa_e08_robustness.py` | E08: seven corruptions (and translation) × five severities, threshold frozen on clean data | `robustness_study.py` |
| `visa_e08b_input_guards.py` | E08b: do the exposure / focus guards catch what breaks the operating point? | `guard_study.py` |
| `visa_g4_translate_border.py` | G4: is the translation failure the shift or the replicated border strip? | `translate_border_study.py` |
| `visa_k1_experiments.py` | K1 and E8 runs: reference, ablation sweep, Gate E follow-up, autoencoder, anomalib comparison (C2), MPDD; resumable, `--dry-run` lists the plan | the Kaggle notebook `02_kaggle_experiments.ipynb` |
| `visa_k1_analysis.py` | Analysis of those runs: paired comparisons, Holm, the pre-registered DR-1 decision of the follow-up *(stored)* | `kaggle_studies.py` |
| `visa_e12_confirmation_analysis.py` | **E12**: the pre-registered confirmation of the frozen v1 recipe (ADR-11) | `confirmation_analysis.py` |
| `visa_pareto_figure.py` | Accuracy against latency and memory (`reports/figures/pareto.*`) | `pareto_figure.py` |
| `visa_case_book.py` | Case-book panels, rendered locally (they contain dataset pixels and are never committed) | `case_book.py` |

## MVTec AD 2: why the recipe broke (E13–E20)

| script | experiment | former name |
|---|---|---|
| `ad2_e13_confirmation_analysis.py` | **E13**: candidate v2 against v1 (ADR-13) | `ad2_confirmation_analysis.py` |
| `ad2_e14_capture_conditions.py` | `test_public` by capture condition; the object bootstrap used by later studies | `ad2_condition_study.py` |
| `ad2_e14_photometric_screen.py` | E14: per-image gain, standardization, exposure-augmented bank | `e14_analysis.py` |
| `ad2_e15_lighting_screen.py` | E15: flat-field normalization, relit bank | `e15_analysis.py` |
| `ad2_e16_fewshot_adaptation.py` | E16: a few new-lighting normals added to the bank | `e16_adaptation.py` |
| `ad2_e17_recalibration.py` | E17: recalibration under a new lighting | `e17_recalibration.py` |
| `ad2_e19_resolution.py` | E19: whole-image resolution for the thin-defect categories | `e19_analysis.py` |
| `ad2_b3_pixel_threshold.py` | Open problem B3: the 3σ pixel threshold against a validation pixel quantile *(stored)* | `pixel_threshold_study.py` |
| `ad2_r2_location_normalization.py` | Remedy R2: location-conditional map normalization *(stored)* | `location_normalization_study.py` |
| `ad2_r4_global_branch.py` | Remedy R4: an image-level branch beside the patch score | `global_branch_study.py` |
| `ad2_r10_shading_guard.py` | Remedy R10: a lighting-structure input guard | `shading_guard_study.py` |

## MVTec AD 2: localization rebuilt (E21–E23)

| script | role | former name |
|---|---|---|
| `ad2_e21_mask_rules.py` | Threshold and mask rules (MaskRule, image mark) for SegF1 / ClassF1 *(stored)* | `mask_rule_study.py` |
| `ad2_e21_fusion.py` | P95-normalized map fusion of two or three models *(stored)* | `fusion_study.py` |
| `ad2_e21_threshold_transfer.py` | Split-half test: per-category against one global mask rule *(stored)* | `threshold_transfer_study.py` |
| `ad2_e23_head_features.py` | E23 step 1 (GPU): per-block maps of both components on held-out and synthetic images | `head_features.py` |
| `ad2_e23_fusion_head.py` | E23 step 2 (CPU): the head trained on synthetic defects, against the fixed rule | `fusion_head_study.py` |
| `ad2_e23_hybrid_check.py` | v6's maps built exactly as the export builds them, scored on `test_public` | `hybrid_maps_check.py` |
| `ad2_e23_hybrid_bootstrap.py` | Object bootstrap of v6's AU-PRO gain over v5 | `hybrid_bootstrap.py` |

## MVTec's server (S1, S2)

| script | role | former name |
|---|---|---|
| `server_proxy.py` | The server's metrics recomputed on `test_public` *(stored)* | `ad2_server_proxy.py` |
| `server_s1_expectation.py` | What the server should report for v1, written before the result | `ad2_server_expectation.py` |
| `server_h4_analysis.py` | ADR-14 H4: v3 against v1 on the private splits (prepared; v3 failed its gate and was never submitted) | `ad2_server_analysis.py` |
| `server_export_submission.py` | Export a submission from a recipe: native float16 maps, PNG masks, optionally the component maps | `export_ad2_submission.py` |
| `server_export_v6_hybrid.py` | Build v6 from v5's kept component maps on the CPU (head maps, v5 masks) | `export_hybrid_from_components.py` |

The five-input variant of the head export failed its pre-registered per-category guard and was
never run. It is in the git history as `scripts/export_head_maps.py` (commit `1a45ebd`).

## Deployment and reporting

| script | output | former name |
|---|---|---|
| `deploy_bench_inference.py` | Latency (p50 / p95 / p99) and peak memory, one process per measurement | `bench_inference.py` |
| `report_figures.py` | `reports/figures/fig1`–`fig8`, the figures of the final report (metrics only, no dataset pixels) | — |
| `report_build_notebooks.py` | `notebooks/01`–`04` (data and EDA, VisA GPU experiments, MVTec AD 2 pipeline, results), generated and never hand-edited | `build_notebooks.py` |

Records written before the renaming, such as the run registry and the submission JSON files, name
the scripts as they were called then. Each record also stores its git SHA.

## Modal account selection

`modal_env.py` reads the ignored root `.env`, selects one of five token pairs, and launches a
child command with the standard `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` variables. It never
prints token values or changes the parent shell. Install `requirements-modal.txt` into the
separate `.venv-modal` environment; GPU packages are installed in the remote image later.

```powershell
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --check
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 2 -- modal app list
```

The check is local and reports field presence only. An empty or incomplete selected pair returns
exit code 2. The supplied child command controls whether a remote action occurs.
See [the Modal plan](../docs/15-modal-experiment-and-development-plan.md) for setup, budget and gates.

`modal_prepare_pilot.py` builds the fixed data bundle locally. `modal_pilot.py` prepares the
pinned Linux image/checkpoints and runs M01 through Modal; `modal_verify.py` runs the relevant
CPU model and runner checks in that image. `modal_pilot_report.py` regenerates the pilot report.
`modal_bank_checkpoint.py` provides atomic, checksum-verified bank persistence for later jobs.
`modal_freeze_protocol.py` records object-grouped folds; `modal_image_control.py` computes the
calibrated image-score baseline from stored maps without a GPU.

`modal_prepare_baseline.py` packages the full public splits and historical component controls.
`modal_baseline.py` runs the capped M02a reproduction sequentially, stopping at the first failed
numeric gate. `modal_baseline_report.py` reports component checks separately from the learned head.

```powershell
.\.venv\Scripts\python.exe scripts/modal_prepare_baseline.py
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 1 -- modal run --detach scripts/modal_baseline.py
.\.venv-modal\Scripts\python.exe scripts/modal_baseline_report.py
```

`modal_baseline_diagnostic.py` audits provenance and compares SDPA query backends on frozen
normal-validation images. `modal_baseline_refit_check.py` repeats the full A10 fit and conditionally
completes the final baseline control, while preserving the failed historical rice gate.
`modal_budget_reconcile.py --apply` releases unused completed-call timeout reservations with
checksum-pinned append-only events; failed/unfinished calls retain their full reservation.

`modal_head_cache.py` builds streaming two-fold, self-excluding features and reuses the full-bank
A10 control for application. `modal_head_experiment.py` trains the predeclared LR2/CNN pilots
on CPU after the cache is ready. `modal_head_smoke.py` validates the path on artificial features.
`modal_head_report.py` regenerates report 17 without promoting a one-category result.
`modal_head_hybrid.py` is the registered post-pilot CPU composition follow-up: native float16
learned maps and byte-identical v5 masks. It does not refit a head or select a mask policy.

```powershell
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 1 -- python scripts/modal_head_cache.py
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 1 -- python scripts/modal_head_experiment.py
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 1 -- python scripts/modal_head_experiment.py --candidate cnn2
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 1 -- python scripts/modal_head_hybrid.py
.\.venv-modal\Scripts\python.exe scripts/modal_head_report.py
```

The commands above collect existing runs. Starting new runs reserves budget and requires a
frozen protocol. The completed single-category pilots were launched with
`modal run --detach scripts/modal_head_cache.py`, `modal run --detach scripts/modal_head_experiment.py`
(add `--protocol-file matched-head-cnn2-pilot-v1.json` for CNN2), and
`modal run --detach scripts/modal_head_hybrid.py`, all through `modal_env.py --account 1 --`.
The report generator exports conservative call reservations to `head-budget-ledgers.json` so its
cost summary can be rebuilt without the ignored local ledger files.

`modal_round2_sources.py` fetches checksum-pinned SuperADD, DINOv3 and ISVL source into ignored
artifacts, retaining licenses. `modal_round2_reference.py` evaluates released SuperADD banks
after CPU preparation and a float32 validation feature-parity gate. `modal_round2_residual.py`
runs the compressed INP/residual-head pilot on account 2; it is not full ISVL++ reproduction.
`modal_round2_mask_composition.py` compares mask sources while copying identical continuous maps.
`modal_round2_context_audit.py` replays frozen residual models before fixed-context tiled inference;
it does not train or tune a threshold. `modal_round2_report.py` builds report 18 and snapshots
the explicit-account ledgers, including failed-call reservations.
After the completed measurements, the composition worker was hardened with checksum-verified
category checkpoints and a reservation on each worker entry because Modal preemptions restart
inputs even with `retries=0`. These source changes passed local checkpoint-integrity tests;
they were not used to generate the recorded comparison. Completed-run calls return cached status.

```powershell
.\.venv\Scripts\python.exe scripts/modal_round2_sources.py
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 1 -- modal run --detach scripts/modal_round2_reference.py
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 2 -- modal run --detach scripts/modal_round2_residual.py
```

Collect the existing detached runs without starting another batch:

```powershell
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 1 -- python scripts/modal_round2_reference.py
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 1 -- python scripts/modal_round2_reference.py --screen
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 1 -- python scripts/modal_round2_mask_composition.py
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 2 -- python scripts/modal_round2_residual.py
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 2 -- python scripts/modal_round2_residual.py --variant shared
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 2 -- python scripts/modal_round2_context_audit.py
.\.venv\Scripts\python.exe scripts/modal_round2_report.py
```

The shared-projection follow-up was launched with `modal run --detach scripts/modal_round2_residual.py
--protocol-file residual-lite-shared-pilot-v1.json`. The two-category published-mask extension uses
`modal run --detach scripts/modal_round2_reference.py --protocol-file released-superadd-mask-screen-v1.json`.
Those are compute launches, unlike the collection commands above. Historical M02 caches are
resolved from their exact recorded identity and checked against the manifest, implementation,
recipes and original scored receipt; a different historical worker hash does not trigger a refit.

`modal_full_mask_screen.py` extends the unchanged published-mask policy to can, fabric, rice and
wallplugs, reusing the completed four-category outputs. It uses at most two A10s, image/category
checkpoints, per-entry reservations in separate category ledgers, and explicit volume reloads
between containers. The frozen protocol is `released-superadd-full-mask-screen-v1.json`.
`modal_mask_statistics.py` computes object-paired, class-stratified uncertainty;
`modal_full_mask_report.py` checks every prospective safeguard together and creates report 19.

Collect and report the existing batch:

```powershell
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 1 -- python scripts/modal_full_mask_screen.py
.\.venv\Scripts\python.exe scripts/modal_full_mask_report.py
```

The original launch used `modal run --detach scripts/modal_full_mask_screen.py`. An operational
restart uses the same command with `--resume` after the previous application has stopped;
it preserves the frozen payload, directory, checkpoints and reservations, while recording the
execution revision separately. A restart does not authorize changes to the registered protocol.

`modal_native_cnn_pilot.py` runs the registered workspace-3 paired-resolution CNN pilot.
`modal_native_cnn_training.py` fits matched 64-normal/10k layer2 banks and saves per-image predictions;
`modal_native_cnn_evaluation.py` applies identical native-pixel smoothing, frozen DINO fusion and the v5 mask policy.
`modal_native_cnn_report.py` checks the four registered metric safeguards and writes report 20.
`modal_native_cnn_artifact_audit.py` downloads bank/mask artifacts into the ignored local directory,
then independently recomputes per-image counts against manifest-matched local public ground truth.
The frozen protocol and required SHA-checked imports are described in `docs/18-native-cnn-pilot.md`.

Collect the existing pilot and regenerate its report:

```powershell
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 3 -- python scripts/modal_native_cnn_pilot.py
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 3 -- python scripts/modal_native_cnn_artifact_audit.py download
.\.venv\Scripts\python.exe scripts/modal_native_cnn_artifact_audit.py check
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 3 -- python scripts/modal_native_cnn_artifact_audit.py snapshot
.\.venv\Scripts\python.exe scripts/modal_native_cnn_report.py
```

Compute launch is separate: `modal run --detach scripts/modal_native_cnn_pilot.py --action prepare`,
then `--action run` after the CPU preparation receipt exists. Use account 3 through `modal_env.py`.
After a failed controller, `--action run --resume` retains completed stage receipts and original model/input identity.
The initial relative-path evaluation failure was fixed in `24f9b9e`; its GPU predictions were reused.

`modal_mask_failure_analysis.py` diagnoses the existing masks by label/capture, distance to
true defects and work-grid geometry. Its oracle and perfect-GT-score results are label-aware
development diagnostics, not detector scores. `modal_mask_research_report.py` rechecks the
536 private artifact hashes and writes report 21. No cloud job is launched by these commands:

```powershell
.\.venv\Scripts\python.exe scripts/modal_mask_failure_analysis.py
.\.venv\Scripts\python.exe scripts/modal_mask_research_report.py
```

`modal_component_preserving_mask.py` implements the experimental erosion change only.
It does not replace `MaskRule` or expose a Modal training worker. Research configuration,
normal/public gates and the vector-decoder research plan are in
`configs/experiments/modal/mask-improvement-next-stage-v1.json` and `docs/19-mask-improvement-research.md`.

The first R4 execution is now implemented and complete. `modal_component_mask_screen.py`
runs all eight normal gates before any candidate public scoring, with a 0.60 USD account-1 cap.
`modal_component_mask_audit.py` independently rereads every PNG/GT pair under that same ledger.
`modal_vector_residual_smoke.py` uses only six train normals, checks full-dimensional indexed NN
against the frozen distance arithmetic, and checks both native decoder forward/backward paths.
Its 0.80 USD cap is a sub-envelope of the planned 8 USD account-3 vector stage.
`modal_r4_snapshot.py` records billing only when the corresponding R4 apps have zero tasks.

Collect existing completed work and rebuild report 22 without starting GPU/CPU workers:

```powershell
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 1 -- python scripts/modal_component_mask_screen.py
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 1 -- python scripts/modal_component_mask_audit.py
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 3 -- python scripts/modal_vector_residual_smoke.py
.\.venv\Scripts\python.exe scripts/modal_r4_report.py
```

The original launches used `modal run --detach` on those worker files. A failed-state recovery
adds `--resume`; it preserves the frozen payload and completed stages. Completed runs return
their cached status. This smoke does not fit the planned 10k banks or train/evaluate the head.

The subsequent trained pilot is implemented in `modal_vector_fit.py`, with numerical code in
`modal_vector_fit_features.py`, `modal_vector_fit_training.py` and `modal_vector_fit_evaluation.py`.
Its frozen protocol is `vector-residual-fit-v1.json`: account 3, 7.20 USD remaining within the
8 USD vector envelope, 48/32/16 disjoint normal roles, 10k full-dimensional banks, matched
1,000-step scalar/vector heads and normal/synthetic calibration before conditional public scoring.
The normal-only crop/full-frame diagnostic in `modal_vector_normal_coverage.py` is charged
to that same ledger and changes no weights or operating point.

Read-only collection, local audits and report generation do not launch Modal workers:

```powershell
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 3 -- python scripts/modal_vector_fit_collect.py
.\.venv\Scripts\python.exe scripts/modal_vector_fit_audit.py
.\.venv\Scripts\python.exe scripts/modal_vector_fit_figure.py
.\.venv\Scripts\python.exe scripts/modal_vector_fit_report.py
```

The figure requires all three completed training receipts. `modal_vector_fit_watch.py` is a
bounded read-only progress watcher (via the account-3 launcher). Once the pipeline and diagnostic
apps have no active tasks, `modal_vector_fit_collect.py --final` also saves the billing/app snapshot.
`modal_vector_synthetic_audit.py` reconstructs 384 synthetic samples locally from verified training
normals, saving signal/label statistics only. It neither modifies the generator nor opens public images.
The generated [report 23](../reports/23-trained-vector-residual-pilot.md) retains calibration failures
and requires the full registered comparison against both scalar and M02 before any positive verdict.

`modal_benchmark_target.py` records the public MVTec general-table cutoffs in report 24;
it reads the saved API snapshot by default, and `--refresh` performs a public HTTP GET.
It does not authenticate, submit a run or infer ownership from matching rounded scores.

The independent `modal_subspace_map_pilot.py` compares fixed-EV=0.99 float64 PCA reconstruction
scores with matched full-dimensional KNN maps. Account 3 has a separate 2.40 USD cap; the same
48-normal 10k banks are reused without changing the trained-head protocol. PCA numeric checks,
KNN replay, normal scales and VRAM are checked before public. This H+ bank-based adaptation
differs from the published native DINOv3 7B implementation.

```powershell
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 3 -- python scripts/modal_subspace_collect.py
.\.venv\Scripts\python.exe scripts/modal_subspace_report.py
.\.venv\Scripts\python.exe scripts/modal_benchmark_target.py
```

`modal_subspace_collect.py --final` also records billing after all PCA tasks stop. An archived
app can be verified with its observed `--app-id`: the recorded root must have completed, and
an explicit Modal stop/"already stopped" receipt verifies cleanup. This collector
handles both SDK and filesystem missing-path exceptions before the first timing receipt exists.
The original worker source remains frozen at commit `c907a28`; a changed numerical worker
cannot resume that directory without an explicit execution revision.

`modal_pca_native_fusion.py` replays the old R3 native-CNN/DINO controls before opening candidate
PCA maps, then scores one fixed max(CNN, PCA) policy. It runs on CPU, with a separate 0.60 USD
account-3 ledger. The import-only recovery keeps the original directory, failed reservations
and old/new source hashes in `pca-native-fusion-execution-fix-v1.json` and the study receipts.
Collect an existing run and rebuild report 26:

```powershell
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 3 -- python scripts/modal_pca_native_fusion.py
.\.venv\Scripts\python.exe scripts/modal_pca_native_fusion_report.py
```

```powershell
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 1 -- python scripts/modal_baseline_refit_check.py
.\.venv-modal\Scripts\python.exe scripts/modal_budget_reconcile.py --apply
.\.venv-modal\Scripts\python.exe scripts/modal_baseline_report.py
```

After the first component gate passes, `modal_baseline_batch.py` starts a durable Modal
controller for the remaining categories. It reserves calls against the same 8 USD cap, runs
one category at a time and stops on a numerical failure. It continues when the local client
disconnects. Collect its status/results before regenerating the report:

```powershell
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 1 -- modal run --detach scripts/modal_baseline_batch.py
.\.venv-modal\Scripts\python.exe scripts/modal_env.py --account 1 -- python scripts/modal_baseline_batch.py
.\.venv-modal\Scripts\python.exe scripts/modal_baseline_report.py
```
