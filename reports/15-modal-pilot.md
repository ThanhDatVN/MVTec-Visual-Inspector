# Modal pilot results

Date: 2026-12-02. Stage M01; development hardware pilot.

The selection was frozen before GPU runs in `configs/experiments/modal/pilot-v1.yaml`.
Each category uses 16 training normals, 8 validation normals and 12 test_public images.
No private images or test-fitted parameters are used.

| GPU | Tile batch | Total active seconds | Estimated active USD | Mean DINO p95 ms | Maximum metric delta | Numeric gate |
|---|---:|---:|---:|---:|---:|---|
| A10 | 2 | 213.1 | 0.0839 | 825.2 | 0.001757 | True |
| A10 | 4 | 190.2 | 0.0749 | 842.2 | 0.001757 | True |
| A10 | 8 | 177.2 | 0.0698 | 803.5 | 0.001757 | True |
| L4 | 2 | 338.3 | 0.1050 | 1248.9 | 0.000000 | True |
| L40S | 2 | 132.2 | 0.0833 | 354.8 | 0.027778 | False |

Provisional GPU by measured active job cost among numeric-gate qualifiers: **A10**.

The numeric gate compares image AUROC, AU-PRO@0.05 and SegF1 on identical pilot images.
Its reference is the original L4 batch-2 run.
It checks arithmetic consistency; these small-subset metrics do not establish an accuracy gain.

Tile batch retained for the next baseline: **2**. A batch change must reduce
mean DINO p95 by at least 30% or active job cost by at least 25%, while passing the numeric gate.
Single-run fit/cost differences also contain startup and host variability; replicate before adoption.

DINO banks contain about 11-12k patches/block here; the final recipe permits 100k.
Confirm the GPU and batch choice on full banks before adopting a production recipe.

Latency is warm model-only p95 over 12 images/category, excluding decoding. Cost estimates
use live workspace rates and active worker duration. They exclude startup, idle, image builds,
CPU preparation, storage and failed calls; the reservation ledger and billing snapshot track those separately.

Per-category numbers and identities are in [studies/modal/](studies/modal/).

Next gate: reproduce full-data v6 components, then screen head/reconstruction/speed candidates
under [the research plan](../docs/15-modal-experiment-and-development-plan.md).

## Hardware arithmetic finding

On walnuts, DINO image AUROC is 0.805556 on L4/A10 and 0.833333 on L40S.
L40S changes three normal/anomalous pair orders relative to L4, with a net increase
equivalent to one pair out of 36. This is not a measured accuracy regression.
The absolute metric-consistency gate nevertheless flags it; A10 is the provisional baseline device.
Maximum L40S image-score difference: 0.015289.
A10 also changes two pair orders that cancel in AUROC. Equal summary metrics do not imply
bit-identical predictions. Use fixed-bank raw-map comparisons and the larger dataset in M02
to distinguish numerical rank sensitivity from meaningful generalization effects.

## Image decision control

A separate CPU-only analysis calibrates the maximum of the P95-normalized maps
underlying v5/v6 masks. This is an image-score control, not the v6 learned-head map.
It uses full stored predictions, normal validation calibration and no input guards.

| Category | Image AUROC | False alarms | Recall |
|---|---:|---:|---:|
| can | 0.523 | 43.1% | 45.6% |
| fabric | 0.828 | 10.6% | 56.7% |
| fruit_jelly | 0.905 | 0.0% | 21.7% |
| rice | 0.869 | 0.0% | 46.7% |
| sheet_metal | 0.994 | 0.0% | 77.8% |
| vial | 0.985 | 2.9% | 89.5% |
| wallplugs | 0.654 | 0.0% | 10.0% |
| walnuts | 0.841 | 28.3% | 74.4% |

Pooled FPR: 56/379 = 14.8%. Pooled recall: 387/705 = 54.9%.
The requested 1% calibration target is unattainable in every category; effective bounds
are relaxed and recorded. The shift-sensitive operating point remains a research target.
These are development results from already-used AD2 data, not a new confirmation.

## Verification

112 passed, 8 deselected in 14.42s

The CPU suite ran in the same Linux image as the pilots. Additional local checks cover
credential isolation, stale-cache rejection, synthetic seed identity and checkpoint checksums.
The existing Windows torch installation remains unsuitable for local deep-model execution.

## Billing snapshot

Captured at 2026-12-02T01:59:40.673284+00:00 (UTC). Modal reports
0.4773 USD in ephemeral-app compute and 0.48 USD in credit adjustments.
Net billed cost is 0.00 USD. Billing collection may lag execution.
The 4 USD pilot ceiling includes startup and preparation; active-worker estimates in the table
are a narrower measurement and should not be read as the whole invoice.
