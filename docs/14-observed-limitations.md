# 14 — Observed limitations

[Documentation](README.md) · [Final analysis](../reports/00-final-report.md#8-limitations-and-open-problems) ·
[Negative results](../reports/14-negative-results.md)

This page summarizes measured behavior and interpretation limits. Identifiers used by older
reports are retained for cross-reference.

## Detection and localization

| ID | Observation | Evidence |
|---|---|---|
| A1 | Useful pixel maps can coexist with near-chance image scores | Aggregation studies, E02 and E13 |
| A2 | Resizing can suppress thin defects | EDA and resolution studies E04/E19 |
| A3 | Patch-local retrieval does not directly model object counts or assembly | Global-feature and AD 2 category analyses |
| A4 | High image AUROC does not ensure recall at a frozen operating point | E08, E12, and E13 |
| A5 | Representation improvements do not transfer uniformly across datasets/categories | E8, E13, and E18 |
| A6 | AD 2 localization is category dependent | E21–E23 and the final server evaluation; `can` remains difficult |

## Calibration and robustness

| ID | Observation | Evidence |
|---|---|---|
| B1 | Validation normals may not represent changed-lighting test normals | AD 2 capture-condition analysis |
| B2 | Small calibration sets limit rank-threshold resolution | Evaluation apparatus and recorded effective false-positive rates |
| B3 | A mean-plus-three-standard-deviations pixel threshold can fail on skewed maps | Pixel-threshold and mask-rule studies |
| B4 | Exposure/focus guards do not detect every harmful lighting change | E08b, E13, and guard studies |
| C1 | Optical change can break thresholded decisions before ranking metrics | E08 robustness curves |
| C2 | Real lighting changes require their own evaluation | Recorded private and private-mixed server results |
| C3 | Synthetic corruption results do not establish equivalence to real capture shifts | Robustness and AD 2 analyses |

## Statistical interpretation

Development-selected improvements can shrink on confirmation data (D1). Repeated AD 2
captures require object-level resampling (D2). Bootstrap resolution and multiple-comparison
correction affect the smallest reportable p-value (D3). Small normal test sets make measured
false-positive rates imprecise (D4). Data used for selection do not become untouched held-out
data afterward (D5).

Each server row comes from one recorded submission, with server means rather than per-category
results. The final mask rule was tuned on `test_public`; the private server result is reported
separately. Runtime and memory for v6 were not supplied by the server.

## Engineering interpretation

Historical VRAM accounting (M1), frozen-analysis setting compatibility (M7), and invalid queued
configurations (M8) have documented corrections. T4 batch timing is not a single-image serving
benchmark (M2). CI coverage (M3), report regeneration (M4), acquisition verification (M5), and
dataset-specific near-duplicate coverage (M6) are described by their actual scripts and checks.
Stored float16 maps can produce small re-evaluation differences; analyses use explicit
agreement tolerances (M9).

The reports document the evaluated remedies R1–R11: tiling, location normalization, synthetic
defects, a global feature branch, calibration, photometric transforms, pixel thresholds,
alternative features, grouped resampling, lighting guards, and few-shot adaptation.
Outcomes, including failed variants, are in the experiment reports rather than inferred from
the presence of an implementation.
