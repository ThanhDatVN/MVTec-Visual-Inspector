# Fitting and training guide

Begin with Python3.11/3.12 and a clean CPU development installation. Torch-dependent fitting requires the optional Torch/torchvision dependencies and, for a pretrained backbone, its separately licensed weights. Do not install the historical CUDA stack merely to read results or run core tests.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m inspector fixtures --out data/synthetic
.\.venv\Scripts\python.exe -m pytest -q
```

For a real retrieval experiment, obtain the official dataset, verify its listing, install the appropriate model dependencies, and compose data and recipe configs:

```powershell
inspector run -c configs/data/visa_pcb1.yaml -c configs/recipes/confirmation-v1-patchcore-640.yaml --data-root data/raw/VisA_20220922 --categories pcb1 --seeds 0
```

This is potentially expensive local fitting, not a smoke test or a promise that every machine supports the historical GPU environment. The CLI and generated notebooks share the runner so effective configuration and source identity are recorded consistently. Fit uses normal training samples; thresholds and normalizers retain their permitted calibration source.

The newer native7B studies use recorded Modal image/config/payload revisions, matched normal roles and bounded calls. Some heads use48/8/8 fit/selection/audit roles, but those values are not universal defaults for every experiment. Read the exact contract, source hashes, backend and seed for the selected study. Reusing a directory with a changed worker is not a valid resume.

During this archival task, no paid cloud experiment is authorized. Future cloud execution needs the owner's applicable approval and an account budget snapshot including retained failed-call, egress and storage reservations. Restoring a checkpoint or installing dependencies must not trigger training as a side effect.

Preserve fitted banks, PCA coefficients, decoder weights and calibration statistics if reproducing inference is required. An output-only benchmark archive is not a trained model. See [reproducibility](REPRODUCIBILITY.md) and the private artifact manifest for what is actually available.
