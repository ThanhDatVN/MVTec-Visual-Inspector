# 07 — Method decisions

[Documentation](README.md) · [Final report](../reports/00-final-report.md)

ADR identifiers are retained because code, run records, and reports cite them. This index
summarizes the methodological choices used in the recorded experiments. Configuration files
and linked reports contain the exact settings and outcomes.

## ADR-1 — MVTec AD 2 evaluation

AD 2 supplies small-defect and changed-lighting evaluation with private server ground truth.
Public-development and private-server results are reported separately.

## ADR-2 — Category-specific detectors

The recorded recipes fit a separate detector for each category. The initial AD 2 categories
were `sheet_metal`, `fruit_jelly`, and `walnuts`; later AD 2 evaluation covers all eight.

## ADR-3 — Development use of test_public

Repeated selection on AD 2 `test_public` is development evidence. It is not an untouched
confirmation of the selected mask rule.

## ADR-4 — Implementation and reference separation

Project implementations are distinguished from the pinned anomalib comparator (`owner=lib`).
Reference agreement tests isolate scoring from feature-extraction differences.

## ADR-5 — Recorded comparison criteria

Reports state the comparison, metric, data role, and decision rule used for each study.
Exploratory selection and independent confirmation are labelled separately.

## ADR-6 — Explicit augmentation

The reference recipe has no train-time augmentation. Augmentation variants are separate
configurations rather than implicit changes to the normal memory bank.

## ADR-7 — Finite-sample calibration

With `n` calibration normals, a nontrivial rank threshold has resolution `1/(n+1)`.
The implementation records requested and effective false-positive rates and handles
unattainable requests through an explicit policy.

## ADR-8 — VisA official splits

VisA uses its official one-class split. Validation normals are carved deterministically from
the allowed training data. The dataset license is recorded in [ATTRIBUTION.md](../ATTRIBUTION.md).

## ADR-9 — Conservative rank and strict decisions

The image threshold uses the conservative rank `floor(alpha * (n+1))`, and the decision is
strict `score > threshold`. Tied scores and small calibration sets have dedicated tests.

## ADR-10 — Development and confirmation separation

Three VisA categories support development. The other nine categories evaluate the frozen
recipe in E12; pre-v2 exploratory records are labelled in the archive.

## ADR-11 — Frozen PatchCore recipe

The confirmation recipe uses WRN50 `layer2+layer3`, 640 px inputs, and a fixed 10,000-patch
bank. [E12](../reports/09-visa-confirmation.md) reports its held-out VisA results.

## ADR-12 — MPDD transfer

The VisA recipe is refitted on MPDD training normals without retuning the recipe.
[H1](../reports/10-mpdd-transfer.md) reports the transfer evaluation.

## ADR-13 — AD 2 confirmation

Candidate v2 (`layer2`, 960 px) is compared with v1 on AD 2. The improvement did not confirm;
see [E13](../reports/11-ad2-confirmation.md).

## ADR-14 — Higher-resolution PatchCore

Candidate v3 uses 1280 px input. Category regressions prevented its use as the later submission;
the [AD 2 diagnosis report](../reports/12-ad2-lighting-and-resolution.md) records the outcome.

## ADR-15 — Tiled DINOv3 and WRN50 fusion

Candidate v4 combines tiled DINOv3 ViT-L nearest-neighbour maps with WRN50 maps, normalized
from validation normals. It was superseded before export.

## ADR-16 — DINOv3 ViT-H+

Candidate v5 replaces ViT-L with ViT-H+ and retains the two-component fusion and mask rule.
The exact component configurations are under `configs/models/` and `configs/recipes/`.

## ADR-17 — Final continuous maps and masks

v6 uses a per-category logistic head for continuous maps and keeps v5's binary masks.
[E21–E23 and S2](../reports/13-ad2-localization-and-server.md) report development and server
results; [submission records](../reports/studies/s1-submission/) retain the export details.
