# 03 — Implemented models

[Documentation](README.md) · [Configuration](../configs/README.md) ·
[Method analysis](../reports/00-final-report.md#4-the-final-system-v6)

## Detectors

| Identifier | Implementation | Role |
|---|---|---|
| `random` | [`trivial.py`](../src/inspector/models/trivial.py) | Random-score control for the evaluator |
| `mean_intensity` | `trivial.py` | Global intensity baseline |
| `histogram` | `trivial.py` | Color-distribution baseline |
| `pixel_pca` | `trivial.py` | Linear reconstruction baseline |
| `cae` | [`autoencoder.py`](../src/inspector/models/autoencoder.py) | Convolutional autoencoder with L2/SSIM variants |
| `patchcore` | [`patchcore.py`](../src/inspector/models/patchcore.py) | Frozen-backbone patch retrieval and coreset memory bank |
| `anomalib_patchcore` | [`anomalib_patchcore.py`](../src/inspector/models/anomalib_patchcore.py) | Pinned anomalib comparator, labelled `owner=lib` |
| `tiled_knn` | [`tiled_knn.py`](../src/inspector/models/tiled_knn.py) | Tiled DINOv3 features with per-block nearest-neighbour banks |

All detectors share the fit/score contract in
[`models/base.py`](../src/inspector/models/base.py). The data and trivial-baseline paths do
not require torch; deep models load their optional dependencies when used.

## PatchCore reference recipe

The frozen VisA recipe uses WRN50 `layer2+layer3`, 640 px long-side resizing, a fixed
10,000-patch bank, nearest-neighbour patch scores, image-score reweighting, and Gaussian map
smoothing. Exact settings are in
[`confirmation-v1-patchcore-640.yaml`](../configs/recipes/confirmation-v1-patchcore-640.yaml).

Candidate sampling occurs during feature extraction. Chunked distances and coreset selection
avoid constructing the complete training-patch matrix. Effective candidate and bank sizes are
recorded in the run result.

## Final AD 2 system

v6 combines two frozen feature extractors: tiled DINOv3 ViT-H+ and WRN50 PatchCore at 1280 px.
Component maps are normalized by validation P95. Maximum fusion with the recorded mask rule
produces binary masks; a per-category logistic head produces the continuous maps used for
AU-PRO. Its four features are the two component maps and their local maxima.

The head is fitted on synthetic defects. v6 retains v5's binary masks. The implementation and
submission assembly are indexed in [scripts/README.md](../scripts/README.md); the
[final report](../reports/00-final-report.md#4-the-final-system-v6) gives the complete settings.
