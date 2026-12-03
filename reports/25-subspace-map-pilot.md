# Matched PCA and KNN anomaly map pilot

2026-12-03, Asia/Saigon. Three reused public development categories; no new private evaluation.

Execution: **completed**, phase `paired_map_development_result`.

## Frozen comparison

Protocol and worker were committed as `c907a28` before PCA public feature extraction.
Frozen DINOv3 H+ blocks 7/15/23/31; same 48 bank-only normal originals and same density-selected 10,000 full-dimensional vectors per block.
KNN retains the original centered-fp16/fp32 nearest-distance arithmetic. PCA fits mean/covariance/eigenvectors in float64,
keeps the smallest rank explaining at least 99% normal variance, and scores explicit squared reconstruction residuals in float64.
Each branch divides per-block native scores by its own true-validation-normal P95, then averages four blocks.
Tiles use native 1024 / DINO640 / overlap256, bilinear native reconstruction and central ownership.
No smoothing, morphology, binary masks or operating thresholds are added. Continuous maps are stored and scored as float32.

Normal-only gates check PCA orthonormality, a known orthogonal perturbation score, discarded variance versus explicit residual energy,
KNN replay and <=20 GiB allocated VRAM before public. Normal scales are committed before opening public features.
Public input and ground-truth checksums are checked against the previously frozen manifests; GPU inference does not consume ground truth.

This is an independently implemented mathematical adaptation of [SubspaceAD](https://arxiv.org/abs/2602.23013v3).
The [RIIPS reference](https://github.com/riips/VAND4.0_IndustrialTrack_Regular) uses native DINOv3 7B, the last two blocks and all collected normal tokens.
The H+ model, four blocks, tiled context and density-selected fit distribution here differ from that submission.
No performance claim from the 7B method is transferred to this adaptation.

Matched map-pilot verdict: **PASS**.

| Category | KNN AU-PRO | PCA AU-PRO | Delta | M02 fused full-bank context |
|---|---:|---:|---:|---:|
| can | 0.00000 | 0.00000 | +0.00000 | 0.11188 |
| sheet_metal | 0.23612 | 0.51473 | +0.27861 | 0.57272 |
| wallplugs | 0.04856 | 0.35704 | +0.30848 | 0.54819 |

| Subset | KNN macro | PCA macro | Delta |
|---|---:|---:|---:|
| all | 0.09489 | 0.29059 | +0.19570 |
| regular | 0.11077 | 0.34813 | +0.23736 |
| shift | 0.09346 | 0.28495 | +0.19148 |

| Registered safeguard | Pass |
|---|---|
| all_categories | True |
| macro_aupro | True |
| worst_category | True |
| regular_shift | True |

Primary AU-PRO@0.05 uses the existing 2-million-negative sampling budget and 512-threshold evaluator.
These are point safeguards on development data, one seed; no uncertainty interval or independent confirmation is claimed.
M02 context includes a different full-bank WRN-fused branch and float16 stored maps. It is not the matched control or true LR2/v6.

| Category | PCA ranks by block | Peak allocated GiB | Maximum KNN replay RMS |
|---|---|---:|---:|
| can | 561, 758, 904, 583 | 1.880 | 0 |
| sheet_metal | 598, 761, 936, 470 | 1.875 | 0 |
| wallplugs | 516, 717, 876, 605 | 1.875 | 0 |

A positive result requires a genuine frozen LR2/v6 map comparison and eight-category confirmation before any production proposal.
A failed result stops this fixed EV=0.99 recipe; no rank, layer or fusion sweep is selected from these public results.

M02 fused full-bank three-category macro context: **0.41093**, versus PCA **0.29059**.
A gain over the matched, subset-bank DINO control must not be described as a gain over this stronger fused context or v6.

## Resources

Registered cap **2.40 USD**; retained reservations **1.7802 USD**.
Measured completed worker compute **0.8762 USD**, failed worker compute **0.0000 USD**.
Active estimates exclude startup/build/storage/egress/controller and preempted work lacking a terminal timing receipt; they are not invoices.
Failed and unreceipted reservations remain held. Source, fitted PCA, normalizers and paired maps retain SHA receipts in the private results volume.
Production v6 and src/ are unchanged. The historical rice gate remains failed. This pilot establishes no private top-100 rank.

Post-result can artifact probe: **4 captures from 2 original objects**, SHA and native shape checks passed.
Both maps are finite, nonconstant float32. In the two anomalous captures of one object, every positive pixel scores below
the per-image negative P95; this supports a real low-FPR detection failure in those captures, rather than empty map output.
This small diagnostic is not independent detector accuracy or an operating-point selection.

Final snapshot: **0 active pilot tasks**, workspace gross **3.7919 USD** (lagging SDK meter, including other activity).

Local source/provenance/numerical-receipt consistency audit: **passed**.
Binary PCA artifacts remain private; saved public map SHA values are verified by the CPU evaluator.

Local targeted checks: **46 passed**, Ruff: **passed**.
