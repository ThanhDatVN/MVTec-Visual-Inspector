# MVTec leaderboard targets for the next research stage

Observed 2026-12-03T12:59:51.308354+07:00 from the [public MVTec API](https://www.benchmark.mvtec.com/v1/leaderboard). **1093 result entries**.

The previous v6/S2 upload was scored on benchmark.mvtec.com on 2026-10-15. Its means are retained in `studies/ad2-server/server_means.csv`.
The general table defaults to descending private AU-PRO; users can sort other metric columns. Challenge tables apply separate filters and rules.
The top-100 objective therefore needs an explicit metric. Improving SegF1 alone does not establish top 100 under the default AU-PRO ordering.

| Metric | v6 server mean | Equivalent rank among current displayed means | Position 100 score | Gain needed in points |
|---|---:|---:|---:|---:|
| SegF1 | 53.76 | 114 | 54.87 | 1.11 |
| SegF1Mixed | 51.67 | 88 | 50.43 | 0.00 |
| AucPro | 62.97 | 377 | 77.25 | 14.28 |
| AucProMixed | 60.73 | 327 | 70.35 | 9.62 |
| ClassF1 | 79.28 | 123 | 79.51 | 0.23 |
| ClassF1Mixed | 79.45 | 92 | 79.41 | 0.00 |

Ranks compare the recorded rounded v6 means with this snapshot. They are not a confirmed placement of the published project entry.
The public entry `D - PatchCore` matches all six rounded means; that numerical match alone does not prove ownership or submission identity.
These counts include all returned results, rather than unique teams or challenge-eligible methods. The cutoffs can change with new entries.
Sorted scalar score distributions and source hashes are saved for independent cutoff/rank checks. Private category-level feedback is not used.

## Consequences for experiments

- For private SegF1, the current cutoff is 1.11 points above v6; preserve the mixed split while improving masks.
- For default private AU-PRO, the gap is 14.28 points. Prioritize a stronger continuous-map supplier and compare it directly with LR2/v6,
  holding masks fixed while evaluating that question. Native CNN ranking gains from a subset pilot do not establish this larger gain.
- Test normal-subspace PCA with the current H+ first. It removes the need to learn a synthetic decoder and supplies a distinct anomaly signal.
  The original [SubspaceAD paper](https://arxiv.org/abs/2602.23013) uses PCA reconstruction residuals on frozen normal features.
  The [RIIPS challenge implementation](https://github.com/riips/VAND4.0_IndustrialTrack_Regular) uses native DINOv3 7B with PCA EV 0.99.
  An H+ pilot is an adaptation; it cannot claim the performance of the 7B submission. Only profile a larger GPU after a bounded normal-only feasibility check.
- Keep full-dimensional ISVL++ as a separate released reference. Its decoder/synthesis/postprocessing and threshold bundle differ from the current retrieval head.

No new server upload, private evaluation or production change was performed for this snapshot.
