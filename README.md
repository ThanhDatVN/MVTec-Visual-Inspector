# MVTec Visual Inspector

[![CI](https://github.com/ThanhDatVN/MVTec-Visual-Inspector/actions/workflows/ci.yml/badge.svg)](https://github.com/ThanhDatVN/MVTec-Visual-Inspector/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
[![License](https://img.shields.io/badge/code-MIT-green)](LICENSE)

**Detect industrial defects and locate anomalous pixels using normal training images.**
A research and engineering project by [ThanhDatVN](https://github.com/ThanhDatVN), covering
PatchCore baselines, robustness under changing illumination, and a DINOv3 + PatchCore ensemble.

**English** · [Tiếng Việt](README.vi.md)

[Results](#results) · [Quick start](#quick-start) · [Architecture](docs/architecture.md) ·
[Final report](reports/00-final-report.md) · [Reproduction](#reproduce-the-research)

## At a glance

- **Question:** how far can normal-only defect detection go under limited compute and changing lighting?
- **Evidence:** experiments on VisA, MPDD and MVTec AD 2, with decision rules recorded before
  their corresponding runs and two submissions to MVTec's evaluation server.
- **Implementation:** a Python package, a shared experiment runner, four generated notebooks,
  an HTTP service and a Gradio demo for exported detectors.
- **Compute:** the final AD 2 pipeline used an RTX 3050 with 4 GB VRAM; the VisA GPU sweeps used
  a remote Tesla T4. See the [compute record](reports/00-final-report.md#56-robustness-data-efficiency-and-cost-visa-development).

## Results

Recorded MVTec AD 2 server scores, on a **0–100 scale**. Each cell is
`test_private / test_private_mixed`; higher is better.

| System | AU-PRO@0.05 | SegF1 | ClassF1 |
|---|---:|---:|---:|
| v1: PatchCore, WRN50, 640 px | 37.64 / 35.11 | 26.42 / 23.01 | 73.91 / 76.21 |
| **v6: tiled DINOv3 ViT-H+ + WRN50, learned map fusion** | **62.97 / 60.73** | **53.76 / 51.67** | **79.28 / 79.45** |

Source: [recorded server table](reports/studies/ad2-server/server_means.csv),
[submission records](reports/studies/s1-submission/) and
[final analysis](reports/00-final-report.md#55-the-servers-verdict-s2).
Runtime and memory for v6 were not reported by the server.

![MVTec AD 2 server results and published reference systems](reports/figures/fig1_server_comparison.png)

The experiments follow three stages:

1. **Establish a baseline.** The frozen 640 px PatchCore recipe reached image AUROC **0.981**
   on nine held-out VisA categories and **0.943** on MPDD
   ([VisA](reports/09-visa-confirmation.md), [MPDD](reports/10-mpdd-transfer.md)).
2. **Find the failure mode.** On MVTec AD 2, the same recipe reached AUROC **0.685**.
   Changed illumination caused false alarms; photometric fixes, few-shot adaptation and
   DINOv2 did not resolve the problem ([diagnosis](reports/12-ad2-lighting-and-resolution.md)).
3. **Rebuild localization.** Tiled DINOv3 features, WRN50 maps, a global mask rule and a small
   fusion head produced the final server result
   ([E21–E23](reports/13-ad2-localization-and-server.md)).

**Reading the evidence:** VisA confirmation and MPDD transfer use held-out categories/data.
AD 2 `test_public` became development data after E13; its tuned results are not held-out
estimates. Private server scores are recorded separately. The report documents
[threshold transfer limitations](reports/00-final-report.md#62-thresholds-where-development-optimism-lives)
and [41 negative results](reports/14-negative-results.md).

## Quick start

Use **Python 3.10–3.12**; Python 3.11 is the reference environment. Run commands from the
repository root after activating the virtual environment.

<details open>
<summary>Windows PowerShell</summary>

```powershell
git clone https://github.com/ThanhDatVN/MVTec-Visual-Inspector.git
cd MVTec-Visual-Inspector
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

If script activation is disabled, use `.\.venv\Scripts\python.exe` instead of `python`
and `.\.venv\Scripts\inspector.exe` instead of `inspector`.

</details>

<details>
<summary>Linux / macOS</summary>

```bash
git clone https://github.com/ThanhDatVN/MVTec-Visual-Inspector.git
cd MVTec-Visual-Inspector
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

</details>

**Check the installation without a GPU or a dataset download:**

```bash
python -m inspector --version
python -m pytest -q
inspector fixtures --out data/synthetic
inspector audit -c configs/data/synth_strip.yaml --data-root data/synthetic
inspector run -c configs/data/synth_strip.yaml --data-root data/synthetic --methods mean_intensity --seeds 0 --registry artifacts/smoke/runs
inspector results --registry artifacts/smoke/runs --out artifacts/smoke/results.csv
```

This run uses generated images and a simple intensity baseline to exercise acquisition,
auditing, fitting, evaluation and result export. It is an installation check, not a benchmark.

## Reproduce the research

Install [PyTorch and torchvision](https://pytorch.org/get-started/locally/) for your CPU/CUDA
environment, then install the project extras you need:

```bash
python -m pip install -e ".[torch,notebook,benchmark]"
inspector fetch visa --out data/raw
inspector audit -c configs/data/visa_pcb1.yaml --data-root data/raw/VisA_20220922
inspector run -c configs/data/visa_pcb1.yaml -c configs/recipes/confirmation-v1-patchcore-640.yaml --data-root data/raw/VisA_20220922 --categories pcb1 --seeds 0 1 2 --registry artifacts/reproduction/runs
```

The first model run downloads pretrained weights. Dataset and model downloads need network
access and sufficient disk space. See [configuration composition](configs/README.md) before
changing a recipe, and [final report §9](reports/00-final-report.md#9-reproducing-the-results)
for the complete AD 2 pipeline. New runs should use a separate registry under `artifacts/`.

The [notebooks](notebooks/README.md) provide the same workflow in reading order:

| Notebook | Purpose | Requirements |
|---|---|---|
| [01 · Data and EDA](notebooks/01_laptop_data_and_eda.ipynb) | Download, audit, inspect data, run initial baselines | VisA; GPU for PatchCore cells |
| [02 · VisA experiments](notebooks/02_visa_gpu_experiments.ipynb) | Sweeps, robustness, comparator and MPDD transfer | VisA / MPDD, CUDA; dry run by default |
| [03 · MVTec AD 2](notebooks/03_mvtec_ad2_pipeline.ipynb) | Confirmation, fusion, mask rules and v6 export | AD 2, CUDA, substantial compute; heavy steps disabled by default |
| [04 · Results and figures](notebooks/04_results_and_figures.ipynb) | Inspect committed tables and regenerate figures | CPU; no dataset or model weights |

## How the final system works

```mermaid
flowchart LR
    I[Input image] --> D[Tiled DINOv3 ViT-H+ kNN]
    I --> P[PatchCore WRN50 at 1280 px]
    D --> N[Normalize each map by validation P95]
    P --> N
    N --> M[Max fusion and fixed mask rule]
    N --> H[Per-category logistic head]
    S[Synthetic defects from normal images] -. train .-> H
    M --> B[Binary masks: SegF1 and ClassF1]
    H --> A[Continuous anomaly maps: AU-PRO]
```

The feature backbones stay frozen. The head learns four features: the two normalized component
maps and their local maxima. v6 combines these learned maps with v5's fixed-rule masks.
See the [architecture guide](docs/architecture.md) for module responsibilities and the
[method description](reports/00-final-report.md#4-the-final-system-v6) for exact settings.

## Repository guide

| Path | What belongs here | Start here |
|---|---|---|
| `src/inspector/` | Reusable data, model, metric, evaluation and serving code | [Architecture](docs/architecture.md) |
| `configs/` | Dataset, model and recipe YAML files | [Configuration guide](configs/README.md) |
| `scripts/` | Experiment orchestration, analysis and export commands | [Script index](scripts/README.md) |
| `notebooks/` | Four generated drivers of package/script code | [Notebook guide](notebooks/README.md) |
| `docs/` | Protocol, metrics, decisions and research plans | [Document index](docs/README.md) |
| `reports/` | Final report, experiment reports and committed numerical evidence | [Experiment register](reports/README.md) |
| `tests/` | Unit, leakage, metric-reference and dataset-exclusion checks | [Development guide](CONTRIBUTING.md) |
| `data/`, `artifacts/` | Local datasets and generated outputs; only data manifests are tracked | [Data policy](ATTRIBUTION.md) |

For a first read: **README → [final report](reports/00-final-report.md) →
[experiment register](reports/README.md) → [protocol and decisions](docs/README.md)**.
For code changes, start with [CONTRIBUTING.md](CONTRIBUTING.md).

## Serve an exported detector

The service loads a fitted single-detector artifact with a frozen validation threshold.
The example below serves the v1 PatchCore recipe. The final v6 research pipeline is reproduced
through the AD 2 scripts above.

```bash
python -m pip install -e ".[torch,serve]"
inspector export -c configs/data/visa_pcb1.yaml -c configs/recipes/confirmation-v1-patchcore-640.yaml --data-root data/raw/VisA_20220922 --category pcb1 --out artifacts/pcb1
inspector serve --artifact artifacts/pcb1
# Alternative interactive UI:
inspector demo --artifact artifacts/pcb1
```

FastAPI exposes `GET /health` and `POST /predict`; input guards can return `refused` for exposure
or focus outside the calibration range. `heatmap=true` and `explain=true` request an overlay and
the nearest normal training patch. A CPU [Dockerfile](Dockerfile) is also provided.
Intended use and limitations: [MODEL_CARD.md](MODEL_CARD.md).

## License and citation

Project code is **MIT** ([LICENSE](LICENSE)); vendored anomalib reference code is **Apache-2.0**.
Dataset licenses are separate: **VisA: CC BY 4.0**; **MPDD and MVTec AD 2: CC BY-NC-SA 4.0**.
DINOv3 weights use Meta's DINOv3 License. Dataset images, weights and fitted memory banks are
not distributed here; report figures contain numerical results only.

See [ATTRIBUTION.md](ATTRIBUTION.md) and [NOTICE](NOTICE) for third-party credits and source links.
To cite this project, use [CITATION.cff](CITATION.cff) or GitHub's **Cite this repository** button.
