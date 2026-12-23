# Architecture and code map

[Project overview](../README.md) · [Research documents](README.md) ·
[Configuration](../configs/README.md) · [Development](../CONTRIBUTING.md)

## Separation of responsibilities

| Layer | Responsibility | Location |
|---|---|---|
| Reusable package | Read data, fit/score models, compute metrics, calibrate thresholds, serve artifacts | `src/inspector/` |
| Configuration | Describe data, preprocessing, model and evaluation settings | `configs/` |
| Experiment orchestration | Compose runs, compare predictions, implement study-specific analyses and exports | `scripts/` |
| Interactive entry points | Call package and script APIs in a readable order | `notebooks/` |
| Research record | State hypotheses and decision rules, explain results, retain numerical evidence | `docs/`, `reports/` |

Keep reusable model and metric logic in the package. The AD 2 fusion-head study and final
submission assembly currently live in scripts; the general-purpose service loads a single
exported detector. Serving that detector and reproducing the final v6 ensemble are separate
entry points into the project.

## One experiment, end to end

```mermaid
flowchart TD
    C[Dataset + model + recipe YAML] --> CLI[cli.py]
    CLI --> R[runner.py: run identity and resume]
    R --> D[data/: discover and validate splits]
    D --> M[models/: fit on normal training images]
    M --> E[evaluate.py: collect predictions]
    D --> E
    E --> T[postproc/: validation-only threshold calibration]
    T --> Q[metrics/: evaluate with frozen thresholds]
    Q --> O[Run record: spec, results and provenance]
    O --> S[studies.py and scripts/: comparisons]
    O --> CSV[results.py: registry table]
    S --> REPORT[reports/: evidence and figures]
```

`config.py` resolves `_base_` inheritance, merges overlays and applies CLI overrides.
`runner.py` gives each run an identity, resumes completed work and records the resolved
specification and provenance. The data layer enforces split integrity; the model interface
rejects fitting on test splits. Run `inspector audit` before experiments for content-level
duplicate and mask checks. Thresholds are calibrated from validation normals, then frozen
for evaluation. Raw predictions can be cached locally for later analyses without refitting.

Development analyses may tune a mask rule on AD 2 `test_public`. Those results must remain
labelled as development evidence; the private server evaluation is the final held-out check.

## Package modules

| Module | Role |
|---|---|
| `cli.py`, `__main__.py` | The `inspector` and `python -m inspector` commands |
| `config.py` | YAML composition, overrides and configuration identity |
| `data/`, `fetch.py`, `fixtures.py` | Dataset discovery, split audits, transforms, downloads and procedural test data |
| `models/base.py` | Shared fit/score contract and map geometry |
| `models/trivial.py`, `models/autoencoder.py` | Simple floors and reconstruction baseline |
| `models/patchcore.py`, `models/backbone.py` | PatchCore memory-bank retrieval and backbone features |
| `models/tiled_knn.py` | Tiled DINOv3 nearest-neighbour maps |
| `models/anomalib_patchcore.py`, `models/reference/` | Adapter and vendored reference comparator |
| `metrics/`, `stats.py` | Image/pixel metrics, AU-PRO, statistical comparisons and uncertainty |
| `postproc/` | Thresholds, regions and binary mask rules |
| `evaluate.py`, `runner.py` | Evaluation and reproducible experiment execution |
| `studies.py`, `results.py` | Analyses of stored predictions and registry export |
| `eda.py`, `eda_report.py` | Exploratory statistics and their report writer |
| `robustness/` | Input corruptions used by the robustness studies |
| `pipeline.py` | Export and reload fitted detector artifacts |
| `api/`, `app/` | FastAPI inspection service and Gradio demo |
| `tracking.py`, `utils/` | Optional MLflow tracking, provenance, seeds and memory measurements |

The data, metric and procedural-fixture paths do not require torch. Deep models import torch
when needed; serving, notebooks and tracking have their own optional dependency groups.

## Research and output directories

- `docs/01`–`14`: research protocol and decision history, indexed in [docs/README.md](README.md).
  The numbering preserves the research record; the missing `12` was a local operational guide.
- `reports/00-final-report.md`: the main narrative. `reports/01`–`14` give experiment details.
- `reports/runs/`: committed specifications, scalar results and provenance for historical runs.
- `reports/studies/`: committed aggregate tables, diagnostics and server submission records.
- `reports/figures/`: authored plots of numerical results.
- `data/`: local datasets; Git tracks only `data/manifests/`.
- `artifacts/`: local reruns, prediction caches, fitted banks and exports; excluded from Git.

Keep historical run records unchanged when reorganizing documentation. New work should write
to `artifacts/` using a separate registry. See the [experiment register](../reports/README.md)
for the link between each experiment identifier, report and evidence directory.

## Finding an entry point

| Goal | Entry point |
|---|---|
| Verify an installation | [CPU quick start](../README.md#quick-start) |
| Understand the final method | [Final report §4](../reports/00-final-report.md#4-the-final-system-v6) |
| Run or change a baseline | [Configuration guide](../configs/README.md), `inspector run --help` |
| Reproduce a named experiment | [Script index](../scripts/README.md) and its linked report |
| Read results without data | [Notebook 04](../notebooks/04_results_and_figures.ipynb) |
| Export and serve a detector | [Serving example](../README.md#serve-an-exported-detector), `pipeline.py` |
