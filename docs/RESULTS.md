# Recorded results

Scores below are server-displayed means on a0–100 scale, private/private_mixed. The latest six means were transcribed from the owner's screenshot and independently matched to the exact public method name and project URL. Raw API zero placeholders for runtime/memory are treated as missing, consistent with the UI's n/a.

| Submission | AU-PRO@0.05 | SegF1 | ClassF1 |
|---|---|---|---|
| v1,13 Oct2026 |37.64 /35.11|26.42 /23.01|73.91 /76.21|
| v6,15 Oct2026 |62.97 /60.73|53.76 /51.67|79.28 /79.45|
| Ungated seed0,8 Dec2026 |**71.47 /70.32**|**53.79 /51.69**|**79.10 /79.46**|

The complete ungated system improves AU-PRO over v6 by8.50/9.59 points. SegF1 changes only+0.03/+0.02; ClassF1 changes−0.18/+0.01. The small F1 differences are not established as statistically significant. The private-to-mixed AU-PRO gap falls from2.24 to1.15 points, an observational comparison across different splits rather than a paired proof of a specific lighting effect.

The direct public hard-gate/ungated ablation is68.868843→70.166611 points, gain1.297768. Its paired seed1/2 results are70.074174/70.074333. These public data were reused for development. The server gain over v6 includes multiple supplier/backbone/calibration changes and cannot be attributed entirely to ungating.

At the08 Dec2026 public snapshot of1,117 entries, the private AU-PRO score has comparison rank196 and needs5.88 points to reach the snapshot's100th score77.35. Mixed AU-PRO has rank105; mixed SegF1 and ClassF1 have ranks91 and94. Ties share competition rank; this is not a unique-team or challenge-filtered ranking and may change.

Evidence: [server CSV](../reports/studies/ad2-server/server_means.csv), [analysis receipt](../reports/studies/ad2-server/ungated-20261208/analysis.json), [public snapshot proof](../reports/studies/ad2-server/ungated-20261208/public-api-crosscheck.json), and [visual report](../reports/61-ungated-server-results.md). Native archive validation proves structural integrity, not benchmark quality; reported quality comes from the separate server result.
