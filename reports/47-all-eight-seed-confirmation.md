# All-eight paired seed confirmation

07 December2026, Asia/Saigon. Reused development data; no new private score.

**Both additional seeds pass every registered gate on all eight categories and independently on the six extension categories.** The global sum/clip10 recipe was fixed before either seed's public queries. Deployment remains seed0, with no ensemble or category/seed switching.

| seed | standard native F32 | mining native F32 | selected native F16 | selected minus current |
|---|---:|---:|---:|---:|
| 0 | 0.630570 | 0.669939 | 0.688688 | +0.048868 |
| 1 | 0.627904 | 0.668423 | 0.687945 | +0.048126 |
| 2 | 0.629654 | 0.668456 | 0.688030 | +0.048211 |

| category | selected seed0 | seed1 | seed2 | selected range across seeds |
|---|---:|---:|---:|---:|
| can | 0.280313 | 0.280386 | 0.281702 | 0.001389 |
| fabric | 0.781587 | 0.782742 | 0.781436 | 0.001306 |
| fruit_jelly | 0.536231 | 0.535148 | 0.535094 | 0.001137 |
| rice | 0.754547 | 0.753034 | 0.751788 | 0.002759 |
| sheet_metal | 0.764657 | 0.761926 | 0.763229 | 0.002731 |
| vial | 0.866184 | 0.865973 | 0.865857 | 0.000327 |
| wallplugs | 0.764980 | 0.764327 | 0.764773 | 0.000653 |
| walnuts | 0.761008 | 0.760029 | 0.760365 | 0.000979 |

| confirmation seed/contrast | macro gain | regular gain | shift gain | worst category gain | pass |
|---|---:|---:|---:|---:|---|
| 1/primary | +0.048126 | +0.040546 | +0.048274 | +0.000760 | True |
| 1/pca_tail | +0.046251 | +0.038130 | +0.046623 | -0.000096 | True |
| 1/retained_gain | +0.014142 | +0.012603 | +0.014317 | -0.000867 | True |
| 1/max3 | +0.011064 | +0.008770 | +0.011371 | +0.002122 | True |
| 1/objective | +0.040519 | +0.045830 | +0.039572 | +0.011649 | True |
| 2/primary | +0.048211 | +0.040493 | +0.048391 | +0.000643 | True |
| 2/pca_tail | +0.046336 | +0.038078 | +0.046740 | -0.000213 | True |
| 2/retained_gain | +0.013835 | +0.012335 | +0.014007 | -0.000672 | True |
| 2/max3 | +0.011111 | +0.008742 | +0.011422 | +0.001989 | True |
| 2/objective | +0.038802 | +0.043751 | +0.037921 | +0.017098 | True |

Native F16/F32 maximum metric error is0.00003198, below0.003. In each new seed, mining beats standard in8/8 categories, and selected fusion improves current in8/8. Strong-mask native pixel/image counts match on every subset. Existing can/seed2 scores replay exactly; the24 known-category standard/mining control metrics replay within1e-10.

These results support initialization stability of the matched hard-mining objective and the globally complementary fusion. They do not remove selection optimism from reusing the same1,084 public originals. Can remains the weakest category, near0.28; this is a concrete future ROI/feature-coverage question, not a reason to choose a different seed for it. The replacement-only walnuts failure remains a separate negative result.

The first R59 CPU score was interrupted and its started slot refused automatic re-entry. The failed parent and its unresolved900s reservation remain intact. R26 reuses all original GPU queries and normal calibrations, finishes on CPU and adds the two cached categories through the frozen scorer. All18 calls complete successfully. Worker active estimate is 0.395678 USD against cap2.10; this excludes controller/startup/storage/egress and is not an invoice. The app is stopped and source-audited.

Full execution still requires restored-model parity. The classic numerical diagnosis identifies native CNN arithmetic context, and exact per-supplier context replay now passes12 fixtures. The combined H100 PCA implementation fails its pixel-parity gate; preserve original A100 PCA and H100 mining separately. No threshold, scaler or fitted parameter is recalibrated to hide either failure. The [export plan](../docs/24-research-to-submission.md) records the separate normal/public gates, live30 USD account caps and official archive checks.

[Global family and seed0 selection](46-global-composition-family.md). [Closed confirmation metadata](studies/modal/round26-seed-score-recovery/result.json). The user will submit the finished archive manually after export validation; no web submission has occurred.
