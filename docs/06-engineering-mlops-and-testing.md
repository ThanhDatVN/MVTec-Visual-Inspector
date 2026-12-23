# 06 — Engineering and testing

[Documentation](README.md) · [Architecture](architecture.md) ·
[Development guide](../CONTRIBUTING.md)

## Package and entry points

Reusable data, model, metric, evaluation, and serving logic lives in `src/inspector/`.
Study orchestration and submission assembly live in `scripts/`. Generated notebooks call
these entry points. The [architecture guide](architecture.md) maps modules to responsibilities.

The CLI exposes `fetch`, `fixtures`, `audit`, `eda`, `run`, `results`, `study`, `export`,
`serve`, and `demo`. `python -m inspector` invokes the same command interface.

## Run identity

The runner resolves all effective settings, split listings, seeds, and implementation identity
before fitting. Completed runs resume by run ID. Failures retain their reason. Each result
contains the specification and provenance needed to distinguish it from another run.

[`results.py`](../src/inspector/results.py) defines the exported registry columns.
MLflow tracking is optional. The local registry remains the source of numerical results;
see [experiment records](11-experiment-records.md).

## Feature storage and numerical data

PatchCore samples candidate features during extraction and uses chunked distance operations.
The fixed reference bank contains 10,000 entries. Each run records its effective candidate/bank
sizes and peak host/GPU memory measurements. A new resolution, feature layer, or bank setting
is part of a new run specification.

Prediction maps and fitted banks stay local. Per-run JSON, aggregate CSV/JSON, and authored
plots of numerical results are the published evidence.

## Tests and CI

Procedural fixtures test the package without dataset downloads. The
[CI workflow](../.github/workflows/ci.yml) checks:

- Dataset exclusion in the tracked tree and Git history.
- Ruff, mypy, and wheel construction.
- Core tests on Windows/Linux and Python 3.10–3.12.
- Deep-model CPU behavior without pretrained-weight downloads.
- CLI fixture generation and split auditing.

Notebook tests check schema, Python cell compilation, clean outputs, and deterministic
regeneration from [`report_build_notebooks.py`](../scripts/report_build_notebooks.py).

## Artifacts and serving

`inspector export` saves the fitted bank, metadata, input transform, calibrated threshold,
and provenance. `inspector serve` exposes FastAPI endpoints; `inspector demo` uses the same
artifact in Gradio. The [Dockerfile](../Dockerfile) builds a CPU inference image and mounts
the artifact read-only. See the [serving example](../README.md#serve-an-exported-detector).
