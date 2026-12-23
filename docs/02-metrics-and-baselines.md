# 02 — Metrics and comparisons

[Documentation](README.md) · [Protocol](01-evaluation-protocol.md) ·
[Final report](../reports/00-final-report.md)

## Detection and localization

| Metric | Meaning | Interpretation |
|---|---|---|
| Image AUROC | Ranking of anomalous versus normal image scores | Threshold-free detection; does not establish recall at a deployed threshold |
| Image average precision | Precision–recall summary | Depends on the test-set prevalence and AP convention |
| Recall and realized FPR | Decisions at the frozen validation threshold | Report with sample counts and the calibration source |
| Pixel AUROC | Pixel-score ranking against ground-truth masks | Keep native image geometry and the pixel population fixed |
| AU-PRO@0.05 / @0.30 | Per-region overlap integrated over the specified false-positive range | State the integration limit, connectivity, grid, and negative sampling |
| SegF1 | F1 of thresholded pixel masks | Depends on the mask rule and how pixels are pooled |
| ClassF1 | F1 of image-level decisions | The AD 2 submission derives these decisions from its submitted masks |

Definitions and implementations are in [`metrics/`](../src/inspector/metrics/),
[`evaluate.py`](../src/inspector/evaluate.py), and
[`thresholds.py`](../src/inspector/postproc/thresholds.py). Reports label oracle operating
points explicitly. The final AD 2 server table uses a 0–100 scale; most development tables
store metrics in the 0–1 interval.

## Validation of the evaluator

Procedural fixtures supply random, perfect, and inverted predictions with known behavior.
AU-PRO is checked against an independent reference. Ties, non-finite values, native-resolution
maps, and small calibration sets have dedicated tests. See [validation](13-validation.md).

## Statistical comparisons

Comparisons pair methods on the same evaluation images. The recorded analyses use bootstrap
intervals and Holm correction where specified. AD 2 analyses that group repeated captures
resample objects rather than treating every image as independent. Seed variation and
finite-test-set uncertainty describe different sources of variation.

Historical study tables include their resampling settings and comparison families. Interpret
each result with the protocol recorded for that study; the
[experiment register](../reports/README.md) links those reports and tables.

## Runtime and memory measurements

Latency reports identify hardware, batch size, precision, warm-up, and measurement scope.
Host RSS and GPU memory are recorded separately. The measurements describe the tested
configuration; they are not forecasts for a different machine or a different model recipe.

## Published comparisons

The [server reference table](../reports/studies/ad2-server/published_reference.csv) preserves
the reported sources and score definitions. Compare systems only when dataset, split, metric,
and evaluation conventions agree. The project's server results are recorded in
[server_means.csv](../reports/studies/ad2-server/server_means.csv).
