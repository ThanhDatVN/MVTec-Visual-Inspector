# 08 — Licensing and attribution

[Documentation](README.md) · [Attribution](../ATTRIBUTION.md) · [Notices](../NOTICE)

## Code and third-party components

Project source code uses the [MIT license](../LICENSE). Vendored anomalib reference code
uses Apache-2.0 and carries its original notice and full license text. Built distributions
include the project and reference-component license files.

Pretrained model weights have their own terms. DINOv3 weights use Meta's DINOv3 License.
Weights are downloaded separately and are not redistributed in this repository.

## Datasets and generated material

| Dataset | Recorded license | Published here |
|---|---|---|
| VisA | CC BY 4.0 | Manifests and numerical results; no dataset images |
| MPDD | CC BY-NC-SA 4.0 | Manifests and numerical results; no dataset images |
| MVTec AD / AD 2 | CC BY-NC-SA 4.0 | Manifests and numerical results; no dataset images |

The repository does not distribute dataset pixels, anomaly maps, masks, fitted banks, or
pretrained weights. Case-book images are rendered locally. Published figures plot numerical
results. Dataset and model terms are separate from the source-code license.

[`ATTRIBUTION.md`](../ATTRIBUTION.md) contains citations, source links, and modifications;
[`NOTICE`](../NOTICE) lists the included third-party components. Dataset exclusions are
declared in `.gitignore` and checked by the history-aware license guard in CI.
