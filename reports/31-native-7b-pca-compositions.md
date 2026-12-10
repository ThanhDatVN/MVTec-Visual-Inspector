# Native 7B PCA and fixed map compositions

3 December 2026, Asia/Saigon. Exploratory reused public data, two categories, one normal selection seed.

Primary replacement gate: **PASS**; fixed secondary bounded gate: **PASS**.

## Paired results

| Category | CNN KNN context | CNN+DINO control | Native7B PCA | CNN+native7B PCA primary | Bounded bonus secondary |
|---|---:|---:|---:|---:|---:|
| sheet_metal | 0.554306 | 0.621100 | 0.633758 | 0.633841 | 0.688505 |
| wallplugs | 0.472047 | 0.620293 | 0.682986 | 0.683246 | 0.718388 |
| Macro | 0.513177 | 0.620696 | 0.658372 | 0.658544 | 0.703446 |

| Subset macro | CNN KNN | CNN+DINO | Native7B PCA | Primary replacement | Secondary bounded |
|---|---:|---:|---:|---:|---:|
| regular | 0.591299 | 0.683548 | 0.686599 | 0.692333 | 0.739349 |
| shift | 0.506197 | 0.616189 | 0.656384 | 0.656521 | 0.702609 |

Both policies and their roles were locked before native7B query metrics. The gate requires macro gain >=0.015, worst category >=-0.02, and nonnegative regular/shift macro changes versus the frozen CNN+DINO control.
Standalone PCA is secondary context. A secondary pass does not retrospectively change the primary decision or authorize winner promotion.

## What changed

The public timm DINOv3 ViT7B16 checkpoint, pinned and fully SHA-verified in R10, supplies normalized last-two-block features at native resolution.
All native tokens from the same frozen R3 train64 originals fit each PCA. Float64 centered-moment merges avoid storing all features or subtracting raw second moments; eigh retains 99% variance.
Scores use explicit float64 projection residuals, become float32 on the rectangular patch grid, are bilinearly reconstructed to edge-padded native geometry, cropped, and quarter-area averaged. No PCA smoothing or binary-mask processing is applied.
Each layer is scaled by full-frame validation-normal histogram P95; their mean is scaled by its aggregate P95. No public statistic fits PCA or normalization.

Primary: `max(same frozen CNN/P95, normalized native7B PCA)`, replacing old DINO.
Secondary: `B + .1*min(max(PCA-1,0),3)*(B>=1)`, retaining the frozen CNN+DINO control B.

This whole branch change includes backbone, feature width, native context, layers and token sampling relative to earlier H+ studies. It does not isolate capacity alone or reproduce RIIPS bit for bit.
The timm RoPE compatibility policy is BF16-rounded periods retained in FP32. The encoder and checkpoint remain frozen; no optimizer, source-head fit, layer search or fusion-weight sweep occurs.

## Normal checks and replay

| Category | Train originals | Tokens per layer | PCA ranks | Validation normals | Peak normal VRAM GiB |
|---|---:|---:|---|---:|---:|
| sheet_metal | 64 | 1,115,136 | 781, 517 | 19 | 14.695 |
| wallplugs | 64 | 1,253,376 | 1057, 789 | 33 | 14.931 |

Both normal stages passed before any new public query. Orthogonality, a known 0.25 orthogonal probe and covariance discarded-energy checks passed at 1e-8 tolerance.
These gates establish numerical/geometry/scale validity, not normal false-positive guarantees. The streaming merge also matches independent NumPy two-pass covariance on unequal blocks with large offsets.
All 264 public identities match frozen controls. All 12 CNN/control category/subset scores replay exactly. CPU scoring uses saved source maps, checked SHA/key markers and GT manifests, native reconstruction, 512 thresholds, 2M sampled negatives and seed 0.
The deterministic composed arrays are reconstructible from those saved sources and the two fixed formulas. No new masks or classification/SegF1 result is claimed.

## Resources and decision scope

Cap **2.00 USD**; held reservations **1.963212 USD**; completed worker active estimate **1.439634 USD**, failed **0.000000 USD**.

Active estimates exclude controller, startup/build, storage and egress and are not invoices. The completed root and explicitly identified app shutdown have zero active tasks.
Local targeted checks: 23 passed; Ruff passed. Local source/identity/numerical/replay audit passed. Production src and the frozen baseline remain unchanged.

An eight-category, properly frozen confirmation and genuine v6/LR2 comparison remain necessary. These repeatedly reused two-category public outcomes do not establish private rank or top100. Historical rice reproduction remains failed.

See [paper-guided next steps](../docs/21-paper-guided-improvements.md), [result](studies/modal/dinov3-7b-map-pilot/query-result.json), [audit](studies/modal/dinov3-7b-map-pilot/artifact-audit.json),
[summary](studies/modal/dinov3-7b-map-pilot/summary.json), [budget](studies/modal/dinov3-7b-map-pilot/query-budget-ledger.json), and [shutdown](studies/modal/dinov3-7b-map-pilot/query-final-billing-and-apps.json).
