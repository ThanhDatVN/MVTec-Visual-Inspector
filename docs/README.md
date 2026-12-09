# Technical guide and research documents

Read the current guide for mechanisms, assumptions and experimental interpretation. The numbered
documents below preserve protocols and decisions at the time of each experiment; later outcomes
do not retroactively make an unsuccessful method successful.

| Topic | Guide |
|---|---|
| Architecture and method | [Architecture](ARCHITECTURE.md), [methodology](METHODOLOGY.md), [model design](MODEL_DESIGN.md) |
| Data and fitting | [Dataset](DATASET.md), [data pipeline](DATA_PIPELINE.md), [training guide](TRAINING_GUIDE.md) |
| Measurement and evidence | [Evaluation](EVALUATION_GUIDE.md), [experiments](EXPERIMENTS.md), [results](RESULTS.md), [error analysis](ERROR_ANALYSIS.md) |
| Reproduction and operation | [Reproducibility](REPRODUCIBILITY.md), [pinned archive restoration](ARCHIVE_RESTORE.md), [deployment](DEPLOYMENT.md), [troubleshooting](TROUBLESHOOTING.md) |
| Research judgment | [Limitations](LIMITATIONS.md), [lessons](LESSONS_LEARNED.md), [future work](FUTURE_WORK.md) |
| Archival status | [Audit](../PROJECT_AUDIT.md), [storage](../STORAGE_REPORT.md), [publication plan](../PUBLICATION_PLAN.md), [risks](../RISK_REGISTER.md) |

## Historical protocols

These documents were written before or alongside the experiments: what the project set out to
test, how it would measure it, and what it decided at each gate. The results are in
[reports/](../reports/README.md), starting with the
[final report](../reports/00-final-report.md).

A pre-registration is the commit that added a decision rule here *before* the run it governs. The
git history of these files is therefore part of the evidence.

| # | document | what it fixes |
|---|---|---|
| 01 | [Charter and frozen protocol](01-charter-and-protocol.md) | Problem statement, splits and their roles, leakage rules L1–L7, the operating point |
| 02 | [Metrics and baselines](02-metrics-and-baselines.md) | Metric definitions, the external baseline matrix, decision rules DR-1 … DR-5 |
| 03 | [Method ladder](03-method-ladder-and-matrix.md) | Model tiers from trivial floors to retrieval and foundation features |
| 04 | [Roadmap and gates](04-roadmap.md) | The original phase plan and its gates G1–G5 |
| 05 | [Robustness protocol](05-robustness-protocol.md) | Corruption suite, physically scaled severities, reporting |
| 06 | [Engineering, MLOps and testing](06-engineering-mlops-and-testing.md) | Package layout, run registry and identity, CI, memory, serving |
| 07 | [Risks and decision log](07-risks-and-decisions.md) | Risk register and **ADR-1 … ADR-17**, including every candidate recipe and the two server submissions |
| 08 | [Licensing and attribution](08-licensing-and-attribution.md) | Dataset licences and what may be published. Read before publishing anything |
| 09 | [References](09-references.md) | Bibliography, each entry tagged by verification status |
| 10 | [Dataset survey](10-datasets.md) | Which datasets were downloadable, and why VisA, MPDD and MVTec AD 2 |
| 11 | [Experiment plan and run register](11-experiment-plan.md) | Every planned stage: purpose, venue, cost, and the decision rule written before it ran |
| 13 | [External review and research roadmap](13-project-review-and-research-roadmap.md) | Review findings F01–F12 that led to protocol v2, and the research programme |
| 14 | [Open problems and remedies](14-open-problems-and-remedies.md) | Every known gap (A1–M9), measured error, and the remedy tested for it (R1–R11) |
| 15 | [Modal experiment and development plan](15-modal-experiment-and-development-plan.md) | Five-account token setup, 150 USD budget, experiment gates, validation and deployment work after v6 |
| 16 | [Architecture research and ranking roadmap](16-deep-architecture-research.md) | Verified ranking metrics, DINOv3/INP residual decoder, native CNN, calibration, bounded experiments and revised resource proposal |
| 17 | [Eight-category unchanged-mask screen](17-eight-category-mask-screen.md) | Prospective ClassF1/FPR/regression safeguards, object-paired uncertainty, two-GPU execution and per-lane caps |
| 18 | [Matched native CNN pilot](18-native-cnn-pilot.md) | Same normals, lattice and bank size at resize1280/native; native-pixel smoothing, fixed DINO supplier and a 4 USD workspace-3 cap |
| 19 | [Mask improvement research](19-mask-improvement-research.md) | Label-aware FP/geometry diagnosis, component-preserving erosion prototype, full-dimensional retrieval residual decoder and bounded next steps |
| 20 | [Local model fusion plan](20-local-model-fusion-plan.md) | Train-only model fitting, supplier isolation and frozen fusion comparisons |
| 21 | [Paper-guided improvements](21-paper-guided-improvements.md) | Source audits, native 7B feasibility and bounded map experiments |
| 22 | [Next architecture and accumulated results](22-round3-next-architecture.md) | Rounds 3–14: matched controls, negative results, hard-mining replication and failed F7 replacement |
| 23 | [Calibration and category expansion](23-calibration-and-category-expansion.md) | R48 CPU supplier × mapping factorial, fixed contrasts and budget; normal-only profiling before six-category mining extension |

| 24 | [Research to submission](24-research-to-submission.md) | Full-eight mining/tail checks, alternatives, mask replay and conditions for a new server archive |
| 25 | [Next mechanism tests](25-next-mechanism-tests.md) | Public region diagnostics and normal/synthetic hypotheses after sum10 |
| 26 | [Support gates and native probes](26-support-and-native-probes.md) | Prospective R61 gate comparison and capped R60 native7B mechanism screen |
| 27 | [Matched native ablation](27-matched-native-ablation.md) | Capacity/locality/direction family and execution-only completion |
| 28 | [Additive supplier control](28-additive-native-control.md) | One conditional preservation-of-PCA contrast, registered before candidate quality |
| 29 | [Nonlinear direction normal profile](29-directed-mining-normal.md) | Paired pointwise mining with source17/33 and target17 |
| 30 | [Nonlinear direction public pilot](30-directed-public-pilot.md) | Finite self/direct by replace/add family, strict component and utility gates |
| 31 | [Native early exit](31-native-early-exit.md) | Exact intermediate features and bounded warm-runtime comparison |
| 32 | [Spatial refinement](32-spatial-refinement.md) | Finite uniform/RGB diffusion controls with native metrics and seed safeguards |
| 33 | [Trial decision](33-trial-decision.md) | Evidence supporting the ungated trial, closed families and delivery checks |
| 34 | [Post-server analysis and next work](34-post-server-results-and-next-work.md) | Scored ungated result, public mask diagnostics, proposed gates and matched runtime measurement |

[templates/model-card.md](templates/model-card.md) is the template behind
[MODEL_CARD.md](../MODEL_CARD.md).
