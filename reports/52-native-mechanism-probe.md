# Native7B normal and synthetic mechanism probe

08/12/2026, Asia/Saigon.

213 forwards on the original native7B teacher: eight validation/good originals outside training, procedural inputs and fixed synthetic perturbations. No anomaly images, GT, training or private quality. These screens guide a further matched ablation; they do not establish an AU-PRO improvement.

Repeat feature max absolute error: 0.0. All pooled bases pass orthogonality≤1e-4.

| Layer | Heldout procedural variance removed, rank32 | Random control | Synthetic energy retained | Screen |
|---|---:|---:|---:|---|
| 1 | 0.9634 | 0.0090 | 0.7732 | False |
| 5 | 0.9867 | 0.0098 | 0.4610 | False |
| 9 | 0.9662 | 0.0066 | 0.5500 | False |
| 17 | 0.9068 | 0.0076 | 0.6291 | False |
| 25 | 0.8998 | 0.0069 | 0.8577 | True |
| 33 | 0.9110 | 0.0081 | 0.9347 | True |
| 38 | 0.9454 | 0.0079 | 0.9297 | True |
| 39 | 0.9523 | 0.0079 | 0.9487 | True |

Semantic-free inputs do not isolate pure positional variance. The heldout/random controls test reproducibility; loss of synthetic energy can still reject the projection.

| Category | ROI2x/ROI1x small perturbation response, layer39 | Size8 local/off | Pass |
|---|---:|---:|---|
| can | 0.3975243290786497 | 8.394510610205193 | False |
| fabric | 0.3987787117070026 | 284.43812011447034 | False |
| fruit_jelly | 0.4132769918076557 | 8.080865227301357 | False |
| rice | 0.27786492842387994 | 541.0277424734509 | False |
| sheet_metal | 0.19855531156309403 | 85.70490737904676 | False |
| vial | 0.7132917520222228 | 13.31879222716992 | False |
| wallplugs | 0.1725703917183822 | 95.51232551735615 | False |
| walnuts | 0.23011164674472312 | 50.77669060202282 | False |

| Shallower layer | Categories passing sensitivity and locality vs39 | Opens matched ablation |
|---|---:|---|
| 1 | 1/8 | False |
| 5 | 1/8 | False |
| 9 | 3/8 | False |
| 17 | 8/8 | True |
| 25 | 8/8 | True |
| 33 | 8/8 | True |
| 38 | 0/8 | False |

Debiased PCA follow-up: **True**. Matched ROI follow-up: **False**. Directed-layer follow-up: **True**.

One original per category and deterministic checkerboard probes are narrow mechanism evidence. They do not represent real defect variety or prove lighting robustness. Crop context drift and per-layer effective-rank diagnostics are retained in the full receipt. A positive screen requires preregistered normal calibration, matched capacity/compute, all-eight public safeguards and seed confirmation before another full submission.

[Protocol](../docs/26-support-and-native-probes.md), [machine summary](studies/modal/round60-native-mechanism/mechanism-summary.json), [raw result](studies/modal/round60-native-mechanism/result.json).
