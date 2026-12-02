# Attribution

This project uses the MVTec Anomaly Detection datasets, provided by MVTec Software GmbH
under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License
(CC BY-NC-SA 4.0): https://creativecommons.org/licenses/by-nc-sa/4.0/

**MVTec AD 2:**

> Lars Heckler-Kram, Jan-Hendrik Neudeck, Ulla Scheler, Rebecca König, Carsten Steger.
> "The MVTec AD 2 Dataset: Advanced Scenarios for Unsupervised Anomaly Detection."
> International Journal of Computer Vision, 134(4), 2026.
> DOI: 10.1007/s11263-026-02743-0 · arXiv:2503.21622

**MVTec AD (classic):**

> Paul Bergmann, Michael Fauser, David Sattlegger, Carsten Steger.
> "MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection."
> IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2019.
> DOI: 10.1109/CVPR.2019.00982

> Paul Bergmann, Kilian Batzner, Michael Fauser, David Sattlegger, Carsten Steger.
> "The MVTec Anomaly Detection Dataset: A Comprehensive Real-World Dataset for
> Unsupervised Anomaly Detection."
> International Journal of Computer Vision, 129(4):1038-1059, 2021.
> DOI: 10.1007/s11263-020-01400-4

**Changes made:** images were resized, tiled, and photometrically/geometrically corrupted
for robustness evaluation; model-generated anomaly heatmaps are overlaid on some images.

**This work is non-commercial. No dataset images are redistributed in this repository.**

---

## VisA (Visual Anomaly)

This project also uses the VisA dataset, provided by Amazon under the
**Creative Commons Attribution 4.0 International License (CC BY 4.0)**:
https://creativecommons.org/licenses/by/4.0/

> Yang Zou, Jongheon Jeong, Latha Pemula, Dongqing Zhang, Onkar Dabeer.
> "SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection
> and Segmentation." ECCV 2022. arXiv:2207.14315

Accessed 2026-09-22 from https://registry.opendata.aws/visa

**Changes made:** images were resized and photometrically/geometrically corrupted for
robustness evaluation; model-generated anomaly heatmaps are overlaid on some images.

> **Licence discrepancy, resolved.** Some third-party documentation states CC BY-NC-SA 4.0.
> The archive `VisA_20220922.tar` ships a `LICENSE-DATASET` file containing the CC BY 4.0
> text, which agrees with the AWS Open Data registry and the source paper; see
> [reports/02-first-visa-runs-protocol-v1.md](reports/02-first-visa-runs-protocol-v1.md) §0. The project still redistributes
> no images, so the repository guard needs no dataset-specific exception.

**No VisA images are redistributed in this repository.**

---

## MPDD (Metal Parts Defect Detection)

Used for evaluation only (the transfer probe of ADR-12), under the **Creative Commons
Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0)** stated in the
authors' repository: https://github.com/stepanje/MPDD

> Stepan Jezek, Martin Jonak, Radim Burget, Pavel Dvorak, Milos Skotak.
> "Deep learning-based defect detection of metal parts: evaluating current methods in complex
> conditions." 13th International Congress on Ultra Modern Telecommunications and Control
> Systems and Workshops (ICUMT), 2021, pp. 66–71. DOI: 10.1109/ICUMT54235.2021.9631567

**Changes made:** images were resized for inference. **No MPDD images or derived figures are
published by this repository.**

---

## Third-party code used as a test oracle

`tests/reference/anomalib_patchcore.py` excerpts PatchCore scoring and k-center selection from
[anomalib](https://github.com/open-edge-platform/anomalib) v2.3.0 (commit `091ca6a`),
© 2022-2025 Intel Corporation, under the Apache License 2.0 (full text in
`tests/reference/LICENSE-APACHE-2.0.txt`). The modifications are listed at the top of that
file. It is used only by the agreement tests and is not part of the `inspector` package.

`src/inspector/models/reference/anomalib_v2_3_0.py` excerpts anomalib v2.3.0's PatchCore model,
timm feature extractor, k-center coreset and sparse random projection from the same commit, under
the same licence, so the reference pipeline can run as a comparator (`anomalib_patchcore`, owner
`lib`) without installing anomalib. Its modifications are listed at the top of that file.



## Methods and weights used by candidate v4 (ADR-15)

- **DINOv3** backbone weights (`vit_large_patch16_dinov3.lvd1689m`, loaded through timm), © Meta
  Platforms, under the DINOv3 License; Siméoni et al., *DINOv3*, arXiv:2508.10104, 2025. Downloaded
  at run time; no weights are redistributed here.
- `src/inspector/models/tiled_knn.py` and `src/inspector/postproc/binarize.py` reimplement, from
  the papers' descriptions, methods of **SuperAD** (Zhang et al., arXiv:2505.19750, 2025) and
  **SuperADD** (Roming et al., arXiv:2605.14808, 2026). No code is copied from their repositories
  (SuperADD's is CC BY-NC 4.0).

---

## External sources used by the Modal R1/R2 research pilots

`scripts/modal_round2_sources.py` downloads and verifies these pinned source archives into
ignored research artifacts. Their license files are retained in the private runtime image.

- [SuperADD](https://github.com/LukasRoom/SuperADD), commit
  `44cf25144442fbbc1334ea59d1632327a4376d1a`, CC BY-NC 4.0. R1 runs its released inference,
  tiling, scoring and morphology with an adapted checkpoint loader and the authors' released
  category banks. This is distinct from the paper-based reimplementation in `src` above.
- [ISVL++](https://github.com/ISVL119/isvl-plusplus), commit
  `ba197c84a09b7acba4a47f0a6f5a424d6a05a6eb`, CC BY-NC 4.0. R2 imports its aggregation,
  prototype-attention and MLP components for the compressed reconstruction pilot.
- [Meta DINOv3](https://github.com/facebookresearch/dinov3), commit
  `6876159a11b4df116f30f667f8c9888617df0751`, DINOv3 License. R1 uses its native model
  implementation to load inference parameters converted from the pinned timm H+ checkpoint.

Code archives, released banks, converted checkpoints, data pixels and prediction arrays are
not committed here. Pin receipts, modifications, parity checks and measurements are documented
in [report 18](reports/18-modal-reference-and-residual-pilot.md).

---

> ⚠ **Verification pending (Gate P1).** The MVTec AD 2 author list and page numbers above were
> taken from the official dataset page and secondary sources. Confirm them against the published
> IJCV article before this file is published anywhere. An attribution block with the wrong authors
> fails the one obligation it exists to satisfy.
> Tracked as OD in [docs/07-risks-and-decisions.md](docs/07-risks-and-decisions.md).
