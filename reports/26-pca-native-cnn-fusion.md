# Fixed PCA and native CNN map composition

2026-12-03, Asia/Saigon. Post-result exploratory development on sheet_metal and wallplugs.

Execution: **completed**, phase `fixed_fusion_development_result`.

## One registered composition

The R5 PCA signal improved a weak, matched DINO control but remained below the stronger M02 fused context.
This follow-up retains the existing R3 native CNN bank, predictions, sigma-4-native smoothing and normal P95.
Control is the original max(CNN/P95, DINO/P95). Candidate replaces the DINO supplier with the fixed R5 PCA supplier:
`max(same normalized native-CNN quarter map, quarter(R5 normalized four-block PCA mean map))`.
Both use quarter/native reconstruction from the original pipeline. No new training, threshold, layer, PCA rank or fusion-weight search.
The PCA supplier has different normal-bank sampling and context from the old DINO supplier; this tests the whole map replacement.
No binary masks are generated, and production v6 is unchanged.

Protocol `bde6ab2` requires both R3 controls to replay before any candidate PCA map access. Per-category all-image AU-PRO tolerance is 0.002.
The first replay worker stopped on an incorrect import path before control scoring or candidate access.
Import-only execution revision `75d9e07` calls the unchanged function from `inspector.models.base`, matching R3.
The original numerical payload/directory are retained; old and new worker hashes, failure receipt and held reservations are archived.

The original local LR2 feature/component directories named by the v6 export receipt are absent on this machine.
Historical LR2 means below are context only. Passing this pilot cannot establish a reproduced v6 or leaderboard improvement.

## Control replay

| Category | Original R3 AU-PRO | Replayed | Absolute error | Pass |
|---|---:|---:|---:|---|
| sheet_metal | 0.62109952 | 0.62109952 | 0 | True |
| wallplugs | 0.62029271 | 0.62029271 | 0 | True |

Raw CNN banks, per-image checkpoints and bundle values are checked; DINO import hashes, original normal P95, image IDs and GT hashes must match.

Registered fixed-fusion pilot verdict: **FAIL**.

| Category | CNN+DINO control | CNN+PCA candidate | Delta | Historical LR2 context |
|---|---:|---:|---:|---:|
| sheet_metal | 0.62110 | 0.53252 | -0.08858 | 0.58208 |
| wallplugs | 0.62029 | 0.40606 | -0.21423 | 0.60827 |

| Subset | Control macro | Candidate macro | Delta |
|---|---:|---:|---:|
| all | 0.62070 | 0.46929 | -0.15140 |
| regular | 0.68355 | 0.62096 | -0.06259 |
| shift | 0.61619 | 0.45644 | -0.15975 |

| Safeguard | Pass |
|---|---|
| control_replay | True |
| all_categories | True |
| macro_aupro | False |
| worst_category | False |
| regular_shift | False |

AU-PRO@0.05 is computed on saved float32 quarter maps reconstructed to native pixels, with 2M negative sampling budget and 512 thresholds.
Regular/shift are paired on identical IDs and capture order. These are reused public data, two categories and one fixed policy, not independent confirmation.
A pass requires eight-category confirmation and a genuine LR2/v6 map comparison; a fail stops this max-fusion recipe without selecting another weight from public results.

Retain the CNN+DINO supplier. This replacement removes old DINO information while adding PCA, so the regression alone
cannot identify PCA calibration as the sole cause. A CNN-alone and source-dominance diagnostic should precede new fusion weights.
Any learned fusion needs original-separated/cross-fitted normal and synthetic inputs, plus full-frame normal calibration.

## Resources

Cap **0.60 USD**; held reservations **0.2856 USD**.
Measured completed CPU-worker compute **0.0266 USD**, failed CPU-worker compute **0.0042 USD**.
Failed reservations remain held. Active estimates exclude controller/startup/build/storage/egress and are not invoices.
No GPU call, new private submission or production edit was made by this experiment. Historical rice reproduction remains failed.

Final pilot tasks **0**, workspace gross **3.8320 USD** (lagging SDK meter).

Local source/revision/identity consistency audit: **passed**; private map SHA checks run in the CPU workers.

Local targeted checks: **47 passed**, Ruff: **passed**.
