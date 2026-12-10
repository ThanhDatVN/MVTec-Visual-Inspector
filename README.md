# MVTec Visual Inspector

[![CI](https://github.com/ThanhDatVN/MVTec-Visual-Inspector/actions/workflows/ci.yml/badge.svg)](https://github.com/ThanhDatVN/MVTec-Visual-Inspector/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/code-MIT-green)

Latest server result (08 Dec 2026): **ungated sum10 seed0 reaches AU-PRO@0.05
71.47 / 70.32** on private / private_mixed, versus v6's 62.97 / 60.73.
SegF1 is **53.79 / 51.69** and ClassF1 **79.10 / 79.46**; runtime and memory are unreported.
See the [visual results report](reports/61-ungated-server-results.md),
[PDF](output/pdf/mvtec-server-results-20261208.pdf),
[editable Word report](output/docx/mvtec-server-results-20261208.docx) and
[standalone interactive dashboard](output/html/mvtec-server-results-20261208.html).

The English [technical guide](docs/README.md) explains the methodology, assumptions, experimental
controls and limitations. Start with [architecture](docs/ARCHITECTURE.md),
[model design](docs/MODEL_DESIGN.md), [results](docs/RESULTS.md) and
[research lessons](docs/LESSONS_LEARNED.md). The [project audit](PROJECT_AUDIT.md) and
[publication plan](PUBLICATION_PLAN.md) distinguish verified remote copies from remaining recovery gaps.

The approved [private archive recovery receipt](reports/studies/project-audit-20261208/publication-verification.json)
records full SHA-256 download checks for both frozen submissions. This backs up benchmark outputs;
full trained-model/dataset recovery remains a separate, unverified level. Local deletion is not authorized.
The public development score is **0.701666 AU-PRO@0.05** with both additional seed confirmations.
See [support-gate results](reports/51-support-gate-comparison.md),
[seed confirmation](reports/53-ungated-seed-confirmation.md) and the
[matched native ablation](docs/27-matched-native-ablation.md).
Its [new native trial archive is ready](reports/55-ungated-trial-submission.md):
4,090 images / 8,180 files, official checker and complete cloud/local readback passed.
The [matched native family](reports/56-matched-native-family.md) and
[nonlinear direction pilot](reports/58-directed-public-pilot.md) find no eligible candidate.
An [exact early-exit profile](reports/59-native-early-exit.md) speeds feature extraction
by 1.15×/1.98× on eight normals. The [CPU spatial-refinement family](reports/60-spatial-refinement.md)
also fails the incumbent safeguards. The [trial decision](docs/33-trial-decision.md)
retains the globally fixed ungated recipe.

Industrial surface-defect **detection and localization learned from defect-free images only**
(one-class anomaly detection). The project evaluated methods under recorded protocols and tested
on three datasets. The original v1/v6 stage used a laptop GPU with 4 GB of memory; the subsequent
native 7B research and the current ungated submission used separately qualified Modal backends.

**Scored submissions (MVTec AD 2 private splits, MVTec server):**

| system | AU-PRO@0.05 private / mixed | SegF1 private / mixed | ClassF1 private / mixed |
|---|---|---|---|
| v1: PatchCore, WRN50, 640 px (first submission) | 37.64 / 35.11 | 26.42 / 23.01 | 73.91 / 76.21 |
| v6: tiled DINOv3 ViT-H+ + WRN50, learned-head maps | 62.97 / 60.73 | 53.76 / 51.67 | 79.28 / 79.45 |
| **Ungated sum10 seed0: native retrieval + 7B PCA/mining tails (08 Dec 2026)** | **71.47 / 70.32** | **53.79 / 51.69** | **79.10 / 79.46** |

Historical v6 SegF1 is close to the recorded ISVL comparison (53.81 / 51.43) and below the
recorded SuperADD comparison (57.42 / 54.35). These are the report's dated cross-method
comparisons, not a current challenge ranking. v6 met the bar written down before its upload on both splits:
+10 AU-PRO, +20 SegF1, and no ClassF1 loss over v1.

![Evolution of the project's scored submissions](reports/figures/server-20261208-evolution.png)

**Evidence:** [English results](docs/RESULTS.md) summarizes the latest scores and causal limits.
[reports/61-ungated-server-results.md](reports/61-ungated-server-results.md) preserves
the latest scored result, limitations and next steps. [reports/00-final-report.md](reports/00-final-report.md)
preserves the original v1/v6 technical report. [reports/README.md](reports/README.md) is the
experiment register. [docs/](docs/README.md) holds the research documents: protocol, metrics,
decision log, pre-registered experiment plan, review, and open problems.

---

## What the project found

1. **A recipe frozen on three VisA categories held on data that shaped nothing.** PatchCore at
   640 px with a fixed 10k memory bank scores image AUROC **0.981** on nine held-out VisA categories
   ([E12](reports/09-visa-confirmation.md)) and **0.943** on MPDD, another factory and camera
   ([H1](reports/10-mpdd-transfer.md)). Both tests were pre-registered.
2. **The same recipe collapses on MVTec AD 2** (AUROC 0.685, at chance on two categories;
   [E13](reports/11-ad2-confirmation.md)). The false alarms come from **changed light
   direction and colour**, not exposure. Five photometric remedies, few-shot adaptation and DINOv2
   features did not fix it ([E14–E20](reports/12-ad2-lighting-and-resolution.md)).
3. **Localization was rebuilt metric by metric** ([E21–E23](reports/13-ad2-localization-and-server.md)):
   - tiled DINOv3 ViT-H+ nearest-neighbour maps fused with WRN50 at 1280 px;
   - one global mask rule with oriented line closing and an image mark;
   - a small per-category head trained on synthetic defects for the continuous maps.

   Development AU-PRO went from 0.351 to 0.587 and SegF1 from 0.205 to 0.609.
4. **Threshold-free metrics transferred from development to the server; tuned thresholds did
   not.** AU-PRO came out 2 points *above* its development estimate. SegF1 came out 8–9 points
   below, because the mask rule was chosen on `test_public` ([analysis](reports/00-final-report.md#62-thresholds-where-development-optimism-lives)).
5. **The operating point breaks long before the ranking does.** Under blur or over-exposure the
   false-alarm rate reaches 45–100% while AUROC drops by about 0.04. Input guards refuse those
   images ([E08](reports/05-robustness.md)).
6. **A 1% false-alarm target is often not achievable.** A threshold from `n` validation normals
   cannot promise less than `1/(n+1)`. Thresholds use a conservative rank, and an unattainable
   request is relaxed and flagged, never silently missed ([P2](reports/01-evaluation-apparatus.md)).
7. **41 negative results are documented** with their evidence
   ([14-negative-results.md](reports/14-negative-results.md)).

## Current benchmark composition

The latest native-feature research combines normal retrieval evidence with PCA and hard-mining
reconstruction tails. Its globally fixed additive score improves continuous localization ranking;
the mask branch is separately preserved. Seed 0 is deployed; seeds 1/2 are confirmations, not an ensemble.

```mermaid
flowchart LR
    I[High-resolution image] --> R[Native DINO and CNN retrieval]
    I --> P[7B feature PCA residual]
    I --> H[Normal hard-mining reconstruction]
    R --> B[Normalized base evidence]
    P --> T[Calibrated clipped tails]
    H --> T
    B --> F[Globally fixed ungated sum]
    T --> F
    F --> A[Continuous map: AU-PRO]
    B --> M[Preserved mask branch: F1]
```

See [model design](docs/MODEL_DESIGN.md) for the accepted formula and its assumptions. The newer
7B research requires its qualified backends and private fitted assets. It is not packaged as a
drop-in `inspector serve` artifact. Runtime and peak memory for the full latest method are unreported.

## Historical v6 service architecture

```mermaid
flowchart LR
    I["image"] --> A["tiled DINOv3 ViT-H+<br/>kNN to per-block banks"]
    I --> B["PatchCore WRN50<br/>1280 px"]
    A --> F["each map / its validation P95"]
    B --> F
    F --> M["max fusion, threshold 1.3 x P95,<br/>oriented line closing, image mark"]
    F --> H["logistic head trained<br/>on synthetic defects"]
    M --> MASKS["masks: SegF1, ClassF1"]
    H --> MAPS["maps: AU-PRO"]
```

Training-free retrieval on frozen backbones: no network is trained, except a four-feature
logistic head per category. Details and design reasons are in
[final report §4](reports/00-final-report.md#4-the-final-system-v6) and §6.

## Repository layout

```text
docs/                   research documents: protocol, metrics, decision log (ADR-1..17), experiment plan
reports/                00-final-report.md, numbered per-experiment reports, run registry, study tables, figures
src/inspector/          the package
  data/                 dataset layouts, splits, integrity checks, transforms, synthetic defects
  models/               trivial floors, autoencoder, PatchCore, tiled DINOv3 kNN, anomalib reference
  metrics/              AU-PRO, pixel and image metrics, ranking statistics
  postproc/             conservative thresholds, MaskRule binarization, object regions
  robustness/           the corruption suite
  api/, app/            FastAPI service with input guards; Gradio demo
  runner.py, cli.py     the shared runner (run identity, resume) and the `inspector` command
configs/                data, model and recipe YAML (a run = data + model + recipe overlay)
scripts/                study, analysis and export scripts, named <stage>_<experiment>_<topic>.py (scripts/README.md)
tests/                  unit, property, leakage and license-guard tests (no data or GPU needed)
notebooks/              generated drivers for the laptop and Kaggle sessions
```

## Getting started

```bash
python -m venv .venv                                       # everything installs into the venv
.venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.venv/Scripts/python -m pip install -e ".[notebook,dev]"

pytest                                                     # no GPU, no dataset: fixtures are procedural

inspector fetch visa --out data/raw                        # 1.93 GB, no account
inspector audit -c configs/data/visa_pcb1.yaml --data-root data/raw/VisA_20220922
inspector run   -c configs/data/visa_pcb1.yaml -c configs/recipes/confirmation-v1-patchcore-640.yaml \
                --data-root data/raw/VisA_20220922 --categories pcb1 --seeds 0 1 2
inspector results                                          # regenerate reports/results_registry.csv
python scripts/report_figures.py                      # regenerate the report figures
```

The MVTec AD 2 pipeline (fetch, export, the v6 build) is in
[final report §9](reports/00-final-report.md#9-reproducing-the-results).

## Serving

A fitted detector is exported as an **artifact**: the memory bank, plus a `meta.json` that holds
the hyperparameters, the input transform, the threshold frozen on validation normals, and
provenance. No pickle is used. The service never re-derives the threshold.

```bash
inspector export -c configs/data/visa_pcb1.yaml -c configs/recipes/confirmation-v1-patchcore-640.yaml \
                 --data-root data/raw/VisA_20220922 --category pcb1 --out artifacts/pcb1
inspector serve  --artifact artifacts/pcb1            # FastAPI: GET /health, POST /predict[?heatmap=true&explain=true]
inspector demo   --artifact artifacts/pcb1            # Gradio (needs the [serve] extra)

docker build -t mvi-inspector .
docker run --rm -p 8000:8000 -v "$PWD/artifacts/pcb1:/artifact:ro" mvi-inspector
```

`/predict` returns:

- the score and the decision: `normal`, `anomalous`, or `refused` when the exposure or focus
  guards find the input outside the training range;
- the threshold and the false-alarm bound it was calibrated to;
- the location of the map's peak, and the latency;
- optionally, a heat-map overlay on a fixed colour scale.

`explain=true` names the nearest normal training patch to the peak.

The v1 recipe answers in **99 / 102 ms** (p50 / p95) on an RTX 3050 with 0.6 GB of GPU memory, and
in 890 / 957 ms on the CPU. Intended use and limitations are in [MODEL_CARD.md](MODEL_CARD.md).

## Notebooks

The notebooks follow the project in order. Each one drives the package and the scripts and holds
no model code.

| notebook | needs | covers |
|---|---|---|
| [`01_laptop_data_and_eda.ipynb`](notebooks/01_laptop_data_and_eda.ipynb) | VisA, 4 GB GPU | acquisition, integrity audit, EDA and the resolution decision, Tier 0 floors, development PatchCore, studies on stored predictions |
| [`02_visa_gpu_experiments.ipynb`](notebooks/02_visa_gpu_experiments.ipynb) | VisA (+ MPDD), CUDA GPU | reference, ablation sweep (K1), Gate E follow-up (E8), autoencoder, anomalib comparison (C2), MPDD transfer (H1), robustness (E08), analysis |
| [`03_mvtec_ad2_pipeline.ipynb`](notebooks/03_mvtec_ad2_pipeline.ipynb) | MVTec AD 2, 4 GB GPU | fetch, confirmation v2 (E13), the v5 components, fusion and mask rules (E21), the learned head (E23), the v5 and v6 exports |
| [`04_results_and_figures.ipynb`](notebooks/04_results_and_figures.ipynb) | nothing (CPU) | server results against the published systems, held-out tables, AD 2 per-category tables, the eight figures, the run registry |

Notebooks 02 and 03 only print their commands until switched on (`DRY_RUN`, `RUN`). They are
resumable through the run registry, and reruns write next to the committed tables, never over
them. The notebooks are generated by `scripts/report_build_notebooks.py` and never hand-edited.

## Compute

The Modal research round uses five workspaces with 30 USD each. The
[first pilot report](reports/15-modal-pilot.md) records hardware and batch measurements.
Token setup, the isolated `.venv-modal` launcher, budget allocation and experiment gates are in the
[Modal experiment and development plan](docs/15-modal-experiment-and-development-plan.md).
Copy `.env.example` to the ignored `.env` on a new checkout and fill the token pairs locally.
The bounded M01 worker is `scripts/modal_pilot.py`. The
[full-bank component reproduction](reports/16-modal-full-bank-baseline.md) evaluated all eight
categories: seven passed and rice exceeded the numeric tolerance; the historical gate remains failed.
A separate [matched A10 head pilot](reports/17-modal-matched-head-pilot.md) completed on fruit_jelly.
Both CNNs improve map AU-PRO versus a retrained LR2 control but worsen standalone mask F1.
A CPU follow-up of v6's existing composition gives CNN5 AU-PRO 0.5725 versus LR2 0.5218 and
max-rule 0.5574 with byte-identical copied masks. This is one-category development evidence;
the copied mask rule rejects all 20 public normal images. No production recipe was promoted.
The [architecture research and ranking roadmap](docs/16-deep-architecture-research.md) proposes
a DINOv3/INP residual decoder, native-resolution CNN features and mask calibration, with
source-verified benchmark comparisons and a bounded next-round budget.
The [released-reference and residual pilot](reports/18-modal-reference-and-residual-pilot.md)
records actual SuperADD-bank inference, a comparison that holds continuous maps fixed, and
two compressed INP configurations with frozen-weight inference-context audits.
Published masks lift four-category M02-control SegF1 from 0.6149 to 0.6356 and ClassF1 from
0.8419 to 0.8787 with byte-identical map files; walnuts loses SegF1 and vial still rejects every normal.
The compressed models remain below the established controls; they do not reproduce full ISVL++.
The report retains failed attempts, source/checkpoint receipts and account-specific cost envelopes.
The [eight-category extension](reports/19-eight-category-mask-screen.md) rejects global mask replacement:
SegF1 0.6094 → 0.6073 and ClassF1 0.8052 → 0.7770, despite fewer normal false alarms.
The object-paired SegF1 interval spans zero; wallplugs loses 0.0933 SegF1. v6 stays frozen.
The [matched native CNN pilot](reports/20-native-cnn-pilot.md) then completed on workspace 3.
On sheet_metal/wallplugs, native input raises macro AU-PRO from 0.5399 to 0.6207 against the
same-normal/same-bank-size resize control, but SegF1 falls from 0.5587 to 0.5134 and ClassF1
from 0.8205 to 0.8162. It fails the registered pilot; shift-mask false positives dominate the
wallplugs regression. The full-bank M02 anchor and v6/LR2 remain separate comparisons.

The [mask failure analysis](reports/21-mask-failure-research.md) separates false regions from
boundary errors and identifies small-component erosion loss with label-aware diagnostics.
The [next mask research plan](docs/19-mask-improvement-research.md) proposes a tested
component-preserving erosion prototype and a full-dimensional retrieval-residual decoder.
These diagnostics are not new detector accuracy results; no additional cloud job was launched.
The subsequent [bounded R4 execution](reports/22-mask-improvement-experiments.md) completed:
component-preserving erosion fails the eight-category gain gate (SegF1 0.609422 to 0.609411),
with identical classifications/maps and 2,168 native PNGs independently audited.
The full-dimensional residual decoder passes normal-only A10 arithmetic/geometry checks
at 2.425 GiB peak with 580,097 parameters; no head training or new head accuracy is claimed.
The following [trained scalar/vector pilot](reports/23-trained-vector-residual-pilot.md)
completed six heads with 1,000 optimizer steps each and full-dimensional 10k banks.
No category passed both calibration gates, so all three stopped before head public inference.
A frozen can normal probe showed vector false-alarm captures rise from 1/16 crops to 4/16
full images with exact same-context probability replay; scalar stayed at 0/16.
The [public leaderboard snapshot](reports/24-mvtec-leaderboard-targets.md) distinguishes
the current top-100 private SegF1 cutoff (54.87) from the default AU-PRO cutoff (77.25).
An independent [PCA/KNN map pilot](reports/25-subspace-map-pilot.md) uses the same H+ normal
banks to test an additional map supplier; it changes no production mask or recipe.
It passes the matched map gates (macro AU-PRO 0.0949 to 0.2906) but remains below the
stronger M02 fused context (0.4109). A separate fixed PCA/native-CNN composition follows
the replayed R3 control and fails (0.6207 to 0.4693); see [report 26](reports/26-pca-native-cnn-fusion.md).
These results do not establish a v6 or top-100 improvement.

| where | hardware | used for |
|---|---|---|
| laptop | RTX 3050 4 GB, Ryzen 5 6600H, 16 GB RAM | original AD 2 work, including the DINOv3 ViT-H+ export (~9.5 h for eight categories) |
| remote GPU | Tesla T4 16 GB | VisA ablation sweep, autoencoder, anomalib comparison, MPDD (`scripts/visa_k1_experiments.py`) |
| Modal | A10 and CPU workers | bounded AD 2 component, native-CNN, trained-head and PCA pilots; cached CPU map composition |

Earlier bounded research (04 Dec 2026): [matched feature controls](reports/38-matched-layer-controls.md)
trace the metal gain mainly to feature selection and expose wallplugs shift regression.
A fixed, normal-calibrated PCA mean passes the two-category component safeguards
(AU-PRO0.658340→0.704190). Inside F7 the gain falls to0.004757 and wallplugs regresses,
failing the registered quality gate; see [report39](reports/39-balanced-fusion.md).
These reused development results do not establish
a private-score or top-100 improvement.

The [scoring-only controls](reports/40-residual-distribution-scoring.md) and
[robust image-wise residual estimator](reports/41-robust-image-location.md) also fail
the registered quality gates. Exact frozen controls replay successfully; the reports
record the negative results, deterministic-kernel recovery, costs and the next paired
architecture/gradient experiment design. Production remains unchanged.

Earlier bounded research (05 Dec 2026): the [four-head factorial](reports/42-routing-gradient-factorial.md)
finds that normal hard-mining improves two-category macro AU-PRO0.718850→0.756727.
Adding group routing reaches0.757110 but fails the registered added-benefit gate,
so conditional F7 remains unlaunched. Full normal caching passes numerical and memory
checks and exactly reproduces the historical control after500 steps. Normal-shift pixel
false positives still rise; no new mask, private score or top-100 result is established.

Earlier bounded research (05 Dec 2026): [paired new-seed replication](reports/43-hard-mining-seed-replication.md)
passes all five safeguards: mean over seeds1/2 improves AU-PRO0.717473→0.753323,
with gains on both categories and regular/shift. Both seed0 heads replay exactly after
moving to account4. The separately tested F7 supplier replacement fails
(0.703441→0.679772), so production remains unchanged. The next proposed test isolates
bonus calibration from supplier quality using cached normal scores.

Earlier bounded research (06 Dec 2026): the [R48 protocol and category-expansion plan](docs/23-calibration-and-category-expansion.md)
now has a CPU worker, normal-only native-tail calibration, dual historical-control replay and
three fixed quality contrasts. [R48 results](reports/44-normal-tail-calibration.md) pass all three:
macro AU-PRO **0.703441 → 0.754847**, with both categories and regular/shift improving over F7.
All 12 historical metrics replay exactly; 494 CPU tests pass. Worker-active cost is about
0.047745 USD, and the app is stopped. This is reused two-category development evidence;
no mask, private or production improvement is claimed.

## License and attribution

Code: MIT ([LICENSE](LICENSE)). The datasets are **not** redistributed:

- VisA: CC BY 4.0.
- MPDD and MVTec AD 2: CC BY-NC-SA 4.0, used for non-commercial evaluation only.

No dataset image, anomaly map or mask is in this repository. A CI job scans the whole git history
for dataset bytes. The report figures plot metrics only. Attribution and obligations:
[ATTRIBUTION.md](ATTRIBUTION.md), [NOTICE](NOTICE).

Third-party comparators come from [anomalib](https://github.com/open-edge-platform/anomalib) and
are labelled `owner=lib` in every table. The DINOv3 component reimplements SuperADD from its paper;
no code was copied.

## Citation

See [CITATION.cff](CITATION.cff).

The [earlier sum10 trial archive](reports/50-full-native-submission.md) remains available with all8180 native files, official checking and cloud/local SHA readback. The separate ungated recipe passes [seed1/2 confirmation](reports/53-ungated-seed-confirmation.md), with public macros0.700742/0.700743. Its CPU export reuses the qualified private component caches. [Native7B probes](reports/52-native-mechanism-probe.md) led to a finite matched rank/locality/direction family; [normal-only profiling](reports/54-normal-mechanism-profile.md) and [the public protocol](docs/27-matched-native-ablation.md) document its controls. Each Modal account retains the30 USD cumulative cap and2 USD overhead reserve. The user uploads trial archives manually; no new private quality or web score is established.
