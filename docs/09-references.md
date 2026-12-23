# 09 — References

[Documentation](README.md) · [Dataset and component credits](../ATTRIBUTION.md)

## Datasets

| Reference | Use in this project |
|---|---|
| Zou et al., *SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation*, ECCV 2022, [arXiv:2207.14315](https://arxiv.org/abs/2207.14315) | VisA dataset and official one-class split |
| Jezek et al., *Deep learning-based defect detection of metal parts: evaluating current methods in complex conditions*, ICUMT 2021, [dataset repository](https://github.com/stepanje/MPDD) | MPDD transfer evaluation |
| Heckler-Kram et al., *The MVTec AD 2 Dataset: Advanced Scenarios for Unsupervised Anomaly Detection*, IJCV 2026, [DOI](https://doi.org/10.1007/s11263-026-02743-0) | AD 2 dataset, metrics, and server evaluation |
| Bergmann et al., *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019, [DOI](https://doi.org/10.1109/CVPR.2019.00982) | Dataset and anomaly-localization evaluation context |

## Methods and implementation references

| Reference | Use in this project |
|---|---|
| Roth et al., *Towards Total Recall in Industrial Anomaly Detection*, CVPR 2022, [arXiv:2106.08265](https://arxiv.org/abs/2106.08265) | PatchCore retrieval detector |
| Siméoni et al., *DINOv3*, 2025, [arXiv:2508.10104](https://arxiv.org/abs/2508.10104) | Frozen DINOv3 features |
| Zhang et al., *SuperAD*, 2025, [arXiv:2505.19750](https://arxiv.org/abs/2505.19750) | Published method context for the AD 2 implementation |
| Roming et al., *SuperADD*, 2026, [arXiv:2605.14808](https://arxiv.org/abs/2605.14808) | Tiled feature retrieval and published comparison |
| [anomalib](https://github.com/open-edge-platform/anomalib), v2.3.0 | Pinned reference scoring, coreset oracle, and comparator |
| Hendrycks and Dietterich, *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*, ICLR 2019, [arXiv:1903.12261](https://arxiv.org/abs/1903.12261) | Corruption-evaluation context; project severities are defined separately |

Published comparison rows retain their individual sources in
[`published_reference.csv`](../reports/studies/ad2-server/published_reference.csv).
The reports distinguish published reference numbers from this repository's own runs.
