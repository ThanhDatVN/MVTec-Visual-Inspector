# Datasets and access

| Dataset | Role in this project | Evidence boundary |
|---|---|---|
| VisA | Initial development on three categories; later confirmation on the remaining nine | Those confirmation categories are now spent feedback |
| MPDD | Transfer to another acquisition setting | Transfer evidence does not guarantee another factory |
| MVTec AD2 | Difficult high-resolution inspection; public development and server-scored private splits | Eight categories, changed capture conditions, hidden private GT |
| Procedural fixtures | Unit tests, CLI smoke tests and examples | Not benchmark accuracy results |

MVTec AD2 training/validation roles contain normal images. The public test set has labels for development; the private test splits are evaluated through the benchmark server. The latest complete submission contains4,090 original images across private and private_mixed, represented by8,180 prediction files. Input geometry and identity are verified independently of quality scores.

Access datasets from their official sources and retain the exact inventory/hash records. A dataset name alone is not a version. Re-downloads must match the expected file identity before being used to reproduce a run. The archival manifest treats an untested re-download path as UNVERIFIED and does not authorize deletion of the only local copy.

Dataset images, GT masks, crops and prediction arrays do not belong in Git. The existing source MIT license is separate from the dataset terms. MVTec AD2 and MPDD are handled under the recorded CC BY-NC-SA4.0 restrictions; VisA has its own attribution and license record. Consult [ATTRIBUTION](../ATTRIBUTION.md) and the [licensing record](08-licensing-and-attribution.md), rather than assuming all assets share the code license.

Use repository-relative data roots or the explicit CLI `--data-root` argument. Do not copy an absolute path from a historical receipt into a new machine's runtime configuration. Shared Hugging Face/Torch caches outside the workspace are external dependencies, not automatically disposable project files.

Official MVTec information: [dataset and code utilities](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2). The offline personal curriculum includes the concepts, diagrams and procedural exercises without requiring retained dataset pixels.
