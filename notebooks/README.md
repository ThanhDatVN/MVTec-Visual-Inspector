# Notebook guide

[Project overview](../README.md) · [Script index](../scripts/README.md)

The four notebooks follow the project in order and call the package or study scripts.
They contain no model implementation. Start with notebook 04 if you only want to inspect results.

| Order | Notebook | What it does |
|---|---|---|
| 01 | [Data acquisition and EDA](01_laptop_data_and_eda.ipynb) | Download VisA, audit splits, inspect resolution and run initial floors/PatchCore |
| 02 | [VisA GPU experiments](02_visa_gpu_experiments.ipynb) | Reference, ablations, follow-up, autoencoder, anomalib comparator, MPDD and robustness |
| 03 | [MVTec AD 2 pipeline](03_mvtec_ad2_pipeline.ipynb) | Confirmation, component models, fusion, mask rules, learned head and submission exports |
| 04 | [Results and figures](04_results_and_figures.ipynb) | Read committed result tables and regenerate the report figures without datasets |

## Environment

Create and activate the project virtual environment as described in the
[quick start](../README.md#quick-start), then install notebook support and register the kernel:

```bash
python -m pip install -e ".[notebook]"
python -m ipykernel install --user --name mvtec-inspector --display-name "MVTec Inspector"
```

Open the notebooks in a Jupyter-compatible editor and select **MVTec Inspector**.
The `notebook` extra provides the kernel and analysis libraries; install your preferred
notebook frontend separately. GPU cells also need the [torch setup](../README.md#reproduce-the-research).

Notebook 02 defaults to `DRY_RUN`; notebook 03 keeps expensive steps behind `RUN` switches.
Read the commands and resource requirements before enabling them. A dry run prints commands
without executing the underlying experiments. Outputs from reruns go under `artifacts/`.

## Editing and regeneration

Edit [`scripts/report_build_notebooks.py`](../scripts/report_build_notebooks.py), then regenerate:

```bash
python scripts/report_build_notebooks.py
python -m pytest tests/test_notebooks_and_visa.py -q
```

Commit the builder and its generated notebooks together, with no stored cell outputs or execution
counts. Existing tests check that regeneration is deterministic and each Python cell compiles.
Dataset images and generated overlays remain local; see [ATTRIBUTION.md](../ATTRIBUTION.md).
