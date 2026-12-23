# 01 — Evaluation protocol

[Documentation](README.md) · [Metrics](02-metrics-and-baselines.md) ·
[Experiment register](../reports/README.md)

## Data and evaluation roles

Models fit on defect-free training images and return an image anomaly score and a
native-resolution anomaly map. Binary decisions use thresholds calibrated on validation
normals. The final AD 2 ensemble also uses a logistic fusion head trained on synthetic defects.

| Dataset | Role in the recorded experiments |
|---|---|
| VisA | Development on `pcb1`, `macaroni2`, and `capsules`; confirmation on the other nine categories (E12) |
| MPDD | Transfer evaluation with the frozen VisA recipe (H1) |
| MVTec AD 2 `test_public` | Initial confirmation (E13), then development and diagnosis for E14–E23 |
| MVTec AD 2 private splits | Evaluation by MVTec's server; recorded submissions S1 and S2 |

VisA uses the official one-class split. Where a dataset has no validation partition, the data
layer deterministically carves validation normals from training data. Models, feature banks,
and normalization statistics use only their declared fitting partitions.

## Configuration and provenance

Each run records the resolved data/model/evaluation configuration, seed, split listing,
implementation identity, environment, and source commit. A different effective configuration
has a different run identity. The [configuration guide](../configs/README.md) describes YAML
composition; [experiment records](11-experiment-records.md) describes stored provenance.

Images retain their aspect ratio. Model maps are transformed back to native image geometry
before pixel evaluation. Gaussian smoothing is specified in input-image pixels, so its meaning
does not change with native image size.

## Calibration and comparisons

Image decisions use strict `score > threshold`. For a requested false-positive rate `alpha`
and `n` calibration normals, the conservative rank is `floor(alpha * (n + 1))`.
Requests finer than the available calibration sample supports are handled by an explicit policy
and recorded with their effective rate. See [ADR-7 and ADR-9](07-method-decisions.md).

The general detector reports validation-derived operating points and labels any test-label-tuned
oracle separately. The final AD 2 mask rule was selected on `test_public`; its development
results and the subsequent private-server scores are reported separately.

Stochastic comparisons use the recorded seeds. Statistical comparisons distinguish fitting
variation from finite-sample uncertainty, and account for shared test images and repeated
captures where those groups are known.

## Leakage rules

| # | Rule | Enforcing test |
|---|------|----------------|
| L1 | No file appears in more than one split | `test_splits_disjoint` — set intersection on SHA-256 of file bytes, not filenames |
| L2 | No test image influences any fitted parameter | `test_no_test_in_fit` — the fit function's loader dataset is asserted to be split in {train, val} |
| L3 | **Anomaly maps are never min-max normalized using test-set statistics** | `test_normalization_stats_from_val_only` — normalizer is fitted once on validation and frozen; asserts identical fitted min/max for two different test subsets |
| L4 | Thresholds derive from validation normals only (except the labelled oracle) | `test_threshold_provenance` — threshold objects carry `source_split`, asserted `== "validation"` unless `oracle=True` |
| L5 | No augmentation statistic, normalization statistic, or PCA basis is fitted on test data | `test_transform_fit_provenance` |
| L6 | Near-duplicate check between train and test | The [A4 audit](../reports/03-near-duplicate-audit.md) calibrates thumbnail RMSE on within-train neighbors, then checks validation and test; the pHash check remains a diagnostic |
| L7 | Private splits carry no ground truth and no code path reads labels from them | `test_private_split_has_no_gt` |

> **On L3.** Min-max normalizing an anomaly map over the test set is endemic in public
> repositories. It leaks the test distribution into every score and can move pixel AUROC by
> several points. We fit the normalizer once on validation and freeze it.

> **On L6.** Fixed capture rigs make distinct images look similar. The VisA A4 audit found many
> pHash collisions among distinct captures, so its calibrated thumbnail-distance check is the
> recorded cross-split evidence. It found no train/test pixel-identical image.


## Interpreting the evidence

Repeated analysis of development data does not produce an independent confirmation.
The reports identify which data selected each recipe and which data evaluated it afterward.
Historical run records retain their original configuration and source identifiers.
