# Detector model card

## Model

| Field | Recorded value |
|---|---|
| Name and version | `<detector / recipe identifier>` |
| Artifact and source | `<artifact identifier, commit, implementation identity>` |
| Method | `<backbone, feature layers, scoring rule, bank or network settings>` |
| Input and preprocessing | `<color format, geometry, normalization>` |
| Outputs | `<score, map, binary decision, refusal behavior>` |
| Code and component licenses | `<project license and third-party components>` |

## Data and evaluation

Describe the dataset version, category, fitting partition, calibration partition, and evaluation
partition. Identify any development data used to select the configuration and any independent
confirmation. Include dataset attribution and the applicable terms.

Record the threshold source, comparison operator, requested/effective calibration setting,
and any oracle quantities. State the mask and image-decision conventions.

## Results

| Dataset / split | Metric and convention | Recorded result | Evidence |
|---|---|---|---|
| `<dataset / category / split>` | `<metric, scale, operating point>` | `<value and uncertainty>` | `<run / report / table>` |

For measured latency and memory, record the hardware and software environment, batch size,
precision, warm-up, synchronization, and which pipeline stages are included.

## Intended use and observed behavior

Describe the evaluated use case, acquisition conditions, observed failure modes, and scope
of the reported evidence. Distinguish a refused input from a detected anomaly.

## Reproduction

Link the exact configuration, environment, dataset acquisition instructions, and commands for
fitting, evaluation, artifact export, and serving. Preserve source and data identifiers.
