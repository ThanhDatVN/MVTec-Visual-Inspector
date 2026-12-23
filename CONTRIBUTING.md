# Development guide

[Project overview](README.md) · [Architecture](docs/architecture.md) ·
[Configuration](configs/README.md) · [Research protocol](docs/01-charter-and-protocol.md)

## Set up

Use Python 3.10–3.12, create and activate `.venv`, then run:

```bash
python -m pip install -e ".[dev]"
python -m pre_commit install
```

The core test suite uses procedural images and needs no dataset or GPU. Model tests that need
torch are skipped when it is absent. Install the appropriate PyTorch/torchvision build, then
`python -m pip install -e ".[torch]"` for deep-model development. Optional groups are documented
in [`pyproject.toml`](pyproject.toml); the root `requirements-lock.txt` records the historical
experiment environment rather than a portable installation for every machine.

## Make a change

- Put reusable model, data and metric logic in `src/inspector/`.
- Put study orchestration and analysis in `scripts/`; follow its [stage prefixes](scripts/README.md).
- Add experiment settings through YAML instead of embedding local paths in code.
- Edit the notebook builder and regenerate notebooks together; see the [notebook guide](notebooks/README.md).
- Update both [English](README.md) and [Vietnamese](README.vi.md) overview pages when public setup,
  headline results or navigation changes.

## Validate

```bash
python -m ruff check src tests
python -m mypy src/inspector
python -m pytest -q
python -m pytest tests/test_license_guard.py -q --noconftest
```

For changes to model code, also run `python -m pytest tests/models -m "not slow" -q`
with torch installed. These checks match the types of jobs in [CI](.github/workflows/ci.yml),
which covers Windows/Linux on Python 3.10–3.12 and a separate torch CPU job.
Run checks appropriate to the changed behavior; a full research rerun is not required for a
documentation change.

## Preserve the research record

Record a hypothesis and decision rule before a confirmatory experiment. Keep development
results, held-out confirmation and private server scores clearly labelled. Reuse the runner
so results retain their resolved specification, dataset identity, source identity and environment.
The research protocol and the numbered decision log are historical evidence.

Write new runs under `artifacts/`, for example using `--registry artifacts/my-study/runs`.
Do not replace committed `reports/runs/` records or frozen study tables with an exploratory rerun.
Explain any intentional change to published evidence and retain its provenance.

## Data and third-party code

Datasets, model weights, fitted banks and prediction arrays stay local. Repository figures
must plot numerical results without dataset pixels. The dataset-exclusion guard checks tracked
paths and Git history. See [ATTRIBUTION.md](ATTRIBUTION.md) and [NOTICE](NOTICE) for source credits
and licenses. Keep the vendored anomalib comparator and its license intact when refactoring.
