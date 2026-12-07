# Global composition and tail-cap selection

07 December2026, Asia/Saigon. All1084 public originals have been reused for development. The selected score is not an independent generalization estimate.

**Selected globally: additive PCA-current plus mining-tail, mining clip10.** Native float16 macro AU-PRO@0.05 is0.688688 versus current0.639820. All eight categories improve; the minimum category gain is0.000971. Masks, teacher and fitted weights are unchanged. Deployment seed remains0.

| operation | mining cap | macro AU-PRO | eligible |
|---|---:|---:|---|
| max (R56) | 3 | 0.677649 | True |
| sum | 3 | 0.686971 | True |
| max | 10 | 0.681540 | True |
| sum | 10 | 0.688688 | True |

| category | current | mining-tail clip3 | max clip3 | selected sum clip10 | selected delta |
|---|---:|---:|---:|---:|---:|
| can | 0.247499 | 0.250203 | 0.261785 | 0.280313 | +0.032815 |
| fabric | 0.606370 | 0.773638 | 0.772433 | 0.781587 | +0.175217 |
| fruit_jelly | 0.517675 | 0.533925 | 0.523452 | 0.536231 | +0.018556 |
| rice | 0.724893 | 0.752918 | 0.749941 | 0.754547 | +0.029653 |
| sheet_metal | 0.688505 | 0.765397 | 0.749607 | 0.764657 | +0.076152 |
| vial | 0.865213 | 0.857022 | 0.863938 | 0.866184 | +0.000971 |
| wallplugs | 0.718388 | 0.744297 | 0.753227 | 0.764980 | +0.046592 |
| walnuts | 0.750017 | 0.724158 | 0.746813 | 0.761008 | +0.010991 |

| selected contrast | macro delta | regular delta | shift delta | worst category |
|---|---:|---:|---:|---:|
| current | +0.048868 | +0.041120 | +0.049050 | +0.000971 |
| mining_tail | +0.013494 | +0.011986 | +0.013659 | -0.000740 |
| pca_tail | +0.046994 | +0.038705 | +0.047398 | +0.000115 |
| max3 | +0.011039 | +0.008636 | +0.011343 | +0.002246 |

Selected maximum float16/float32 metric error: 0.00004674. All72 current/mining/PCA control metrics replay to1e-10. Max3 control values are SHA-bound to the closed R56 result.

The additive operation contributes more than the larger clip in this finite family: sum3 minus max3 is+0.009321, while sum10 minus sum3 is+0.001718. This supports retaining corroborating supplier evidence. It does not establish mask F1 improvement. The earlier replacement-only formula still fails its walnuts safeguard and remains recorded.

One global recipe was chosen by a rule committed before this family ran: pass every contrast, then highest macro; fixed tie order and validated max3 fallback. No category or seed selection. Public reuse creates selection optimism; subsequent seed replication tests initialization stability, and the user's future server evaluation is the unseen-data check.

![Global composition comparison](figures/composition-family.png)

Both apps are stopped and source-audited. Worker active estimates: R56 0.142928 USD against cap1.25; family 0.117961 USD against cap1.00. These estimates exclude controllers, startup, storage and egress; cumulative meters are not per-study invoices.

[Protocol and full-export conditions](../docs/24-research-to-submission.md). Round19 confirmation v2 freezes sum10 before either new seed opens public RGB/GT. The archive is not ready until confirmation, mask-bank recovery and the full shadow export checks pass.
