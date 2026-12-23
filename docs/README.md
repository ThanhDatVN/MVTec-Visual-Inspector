# Documentation

[Project overview](../README.md) · [Architecture](architecture.md) ·
[Configuration](../configs/README.md) · [Notebooks](../notebooks/README.md) ·
[Development](../CONTRIBUTING.md)

These pages describe the implemented methods, evaluation protocol, recorded experiments, and
reproduction workflow. Results and numerical evidence are indexed in the
[experiment register](../reports/README.md), starting with the
[final report](../reports/00-final-report.md).

| Document | Contents |
|---|---|
| [01 · Evaluation protocol](01-evaluation-protocol.md) | Dataset roles, split separation, calibration, and leakage rules |
| [02 · Metrics and comparisons](02-metrics-and-baselines.md) | Image/pixel metrics, uncertainty, and interpretation |
| [03 · Implemented models](03-models.md) | Baselines, PatchCore, DINOv3, and final map fusion |
| [04 · Workflow](04-workflow.md) | Commands for data audit, experiments, results, and serving |
| [05 · Robustness evaluation](05-robustness-protocol.md) | Corruptions, frozen thresholds, and input guards |
| [06 · Engineering and testing](06-engineering-mlops-and-testing.md) | Package structure, run identity, CI, and artifacts |
| [07 · Method decisions](07-method-decisions.md) | Technical meaning of ADR identifiers used in the reports |
| [08 · Licensing and attribution](08-licensing-and-attribution.md) | Code, datasets, model weights, and redistribution |
| [09 · References](09-references.md) | Sources used by the implementation and evaluation |
| [10 · Datasets](10-datasets.md) | Acquisition commands and expected data layouts |
| [11 · Experiment records](11-experiment-records.md) | Run specifications, provenance, study tables, and submission records |
| [13 · Validation](13-validation.md) | Metric checks, reference agreement, and implementation findings |
| [14 · Observed limitations](14-observed-limitations.md) | Measured failure modes and scope of the evidence |

The document numbers retain identifiers used in existing code and reports. For historical
commit identifiers, see the [history mapping](history.md). The
[model card](../MODEL_CARD.md) describes the exported PatchCore detector.
