# 04 — Workflow

[Documentation](README.md) · [Installation](../README.md#quick-start) ·
[Script index](../scripts/README.md)

Run commands from the repository root with the project environment activated.

## Check the installation

```bash
python -m inspector --version
python -m pytest -q
inspector fixtures --out data/synthetic
inspector audit -c configs/data/synth_strip.yaml --data-root data/synthetic
inspector run -c configs/data/synth_strip.yaml --data-root data/synthetic --methods mean_intensity --seeds 0 --registry artifacts/smoke/runs
inspector results --registry artifacts/smoke/runs --out artifacts/smoke/results.csv
```

Procedural images exercise dataset discovery, split auditing, fitting, evaluation, and registry
export. The analytic evaluator checks are documented in the
[evaluation apparatus report](../reports/01-evaluation-apparatus.md).

## Run an experiment

1. Acquire the dataset using the [dataset instructions](10-datasets.md).
2. Audit the selected category and its splits with `inspector audit`.
3. Compose dataset and model/recipe YAML as described in the [configuration guide](../configs/README.md).
4. Inspect the resolved command with `inspector run --dry-run`, then execute the run.
5. Export the registry table with `inspector results` and use the corresponding analysis script.

Write new runs and derived outputs under `artifacts/`. Historical run records and numerical
tables remain under `reports/` with their original provenance.

## Read or reproduce the recorded studies

The [experiment register](../reports/README.md) maps experiment identifiers to reports.
The [notebook guide](../notebooks/README.md) gives the four interactive entry points.
Notebook 04 reads committed tables and regenerates figures without dataset downloads.

The final AD 2 component exports and v6 assembly are described in
[final report §9](../reports/00-final-report.md#9-reproducing-the-results).

## Export a detector

`inspector export` writes a fitted single-detector artifact. `inspector serve` and
`inspector demo` load that artifact and its calibrated threshold. See the
[serving example](../README.md#serve-an-exported-detector) and [model card](../MODEL_CARD.md).
