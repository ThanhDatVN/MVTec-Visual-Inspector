# 11 — Experiment records

[Documentation](README.md) · [Experiment register](../reports/README.md) ·
[Script index](../scripts/README.md)

## Run specification

A run ID identifies the effective dataset/splits, model and hyperparameters, input transform,
evaluation settings, seed, role, protocol version, and implementation identity. Constructor
defaults are included in the resolved specification.

`reports/runs/<run_id>/` holds the historical `spec.json`, `result.json`, and per-split
prediction JSON. Result records contain status, metrics, provenance, and prediction digests.
Raw maps and fitted model artifacts remain local and are excluded from Git.

## Tables and analyses

| Path | Contents |
|---|---|
| [`reports/results_registry.csv`](../reports/results_registry.csv) | Registry export; one row per completed run |
| [`reports/studies/`](../reports/studies/) | Aggregate numerical analyses and diagnostics |
| [`reports/studies/ad2-server/`](../reports/studies/ad2-server/) | Server scores, reference systems, and development proxies |
| [`reports/studies/s1-submission/`](../reports/studies/s1-submission/) | Export metadata and checker/archive records for the submissions |
| [`reports/archive/`](../reports/archive/) | Labelled exploratory results from the earlier protocol |

The [experiment register](../reports/README.md) maps P2/P3, E00–E23, K1, H1, S1, and S2 to
their reports. Each report states the data role, comparison, exact analysis, and outcome.

## Reproducing a table

Use the report's recorded recipe and source identity. `inspector results` regenerates a
registry table; study scripts aggregate the corresponding run records. Store reruns in a
separate registry under `artifacts/` and compare their settings before interpreting a difference.

Historical provenance stays as recorded. [history-map.csv](history-map.csv) resolves commit
identifiers changed by metadata normalization. That mapping does not change experiment
configurations, implementation hashes, or reported results.
