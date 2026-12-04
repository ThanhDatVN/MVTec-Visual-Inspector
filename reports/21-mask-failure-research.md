# Mask failure mechanisms and next research

Current follow-up (04 December 2026): [fixed-reference 7B NN experiments](36-fixed-reference-nn.md)
separate architecture quality from illumination correction. R30b stops before public: the
normal-response projection also removes most of the local-change proxy. Uniform soft
shrinkage cannot satisfy both registered proxy gates on sheet_metal. This later evidence
does not change the historical measurements below.

Measured: 2026-12-03, Asia/Saigon. Existing public development data.

**No new detector is evaluated in this report.** Ground-truth-score replay and oracle masks below are label-privileged diagnostics.
No new Modal job was launched. V6 is unchanged. Implementation and budget proposals are in [the mask research plan](../docs/19-mask-improvement-research.md).

## False positives within and between images

| Category | Arm | FP pixels on normal images | FP pixels on anomalous images | Share on anomalous images | Original SegF1 | Perfect-normal-rejection oracle SegF1 |
|---|---|---:|---:|---:|---:|---:|
| sheet_metal | resize1280 | 656 | 2,207,073 | 99.97% | 0.5593 | 0.5593 |
| sheet_metal | native | 992 | 2,189,553 | 99.95% | 0.5611 | 0.5612 |
| wallplugs | resize1280 | 281,216 | 546,563 | 66.03% | 0.5581 | 0.6196 |
| wallplugs | native | 731,792 | 746,576 | 50.50% | 0.4656 | 0.5882 |

Perfectly identifying all normal images, then deleting only their masks, gives native macro SegF1 **0.5747**.
The separately identified M02 full-bank anchor on these categories is **0.6468**.
This oracle holds every anomalous-image mask fixed; it bounds that particular image-gate action, not every possible detector.

## Distance of false-positive pixels from real defects

Distances are native-pixel Euclidean distances to the nearest GT-positive pixel within the same anomalous image.
Normal images have no defect boundary and are excluded from this distance table.

| Category | Arm | FP at distance 0 to 4 | 4 to 16 | 16 to 64 | Over 64 | Normal masks of at most 64 pixels / rejected normals |
|---|---|---:|---:|---:|---:|---|
| sheet_metal | resize1280 | 298,685 | 609,021 | 621,731 | 677,636 | 21 / 22 |
| sheet_metal | native | 300,606 | 594,635 | 599,657 | 694,655 | 21 / 24 |
| wallplugs | resize1280 | 10,317 | 2,838 | 0 | 533,408 | 17 / 60 |
| wallplugs | native | 17,081 | 13,242 | 14,353 | 701,900 | 13 / 60 |

On anomalous wallplugs images, **94.02%** of native FP pixels are more than 64 native pixels from GT.
This supports testing region discrimination and normal-context features; boundary refinement alone does not address these remote false regions.
Tiny normal masks are an area diagnostic; their area alone does not prove that the image-mark code created them.

## Ground truth score replay and work-grid geometry

| Category | GT-positive pixels | GT components | Median component area | Arbitrary quarter-grid oracle F1 | Perfect-GT-score v5 replay F1 |
|---|---:|---:|---:|---:|---:|
| can | 15,348 | 96 | 121.5 | 0.7885 | 0.2894 |
| sheet_metal | 2,321,826 | 450 | 876.0 | 0.9534 | 0.8628 |
| wallplugs | 1,214,125 | 90 | 1928.0 | 0.9850 | 0.9490 |

The quarter-grid oracle chooses arbitrary work cells using GT, with exact nearest-upsampling pixel ownership.
Its pooled optimum sorts cells by GT-positive fraction. It excludes morphology and is a representational ceiling, not attainable detector performance.
Perfect-GT-score replay instead supplies the binary GT as a continuous 0/1 map at fixed tau 0.5.
It is not an upper bound for a detector with morphology, because a different pre-morphology map could compensate for erosion.

| Can perfect-GT-score replay | Pixel TP | Pixel FP | Pixel FN | F1 |
|---|---:|---:|---:|---:|
| v5 | 2,610 | 78 | 12,738 | 0.2894 |
| v5_without_erosion | 12,570 | 4,038 | 2,778 | 0.7867 |
| quarter_threshold_only | 11,022 | 2,322 | 4,326 | 0.7683 |

The large can replay loss identifies an erosion failure mode on ideal small regions; it does not establish a gain on noisy model maps.
The new prototype restores only components completely deleted by erosion. It has not yet been scored on public model maps.

## Validation and scope

All **536** downloaded mask/bank/metadata inputs were SHA-256 rechecked.
The ground-truth manifests match the scored public splits. No dataset pixels are committed.
Five targeted tests cover the oracle against exhaustive masks, nondivisible grids, morphology preservation and image-decision invariants.
Published-source comparisons and the planned scalar/vector ablation are documented separately; no training or new ranking is claimed.
