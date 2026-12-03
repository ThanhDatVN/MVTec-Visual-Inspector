# Native covariance metric KNN pilot

Completed **3 December 2026**, Asia/Saigon. **Reject full pooled-OAS whitening on these native CNN descriptors.** It reduced two-category macro AU-PRO@0.05 from **0.513177 to 0.079225**, so the registered conditional fusion was not evaluated.

## Registered metric combination

The preceding PCA/OAS scorers replaced KNN support modeling and failed. This experiment retained the exact R3 10k coreset, all 512 descriptor dimensions, WRN layer2 weights, native geometry and sigma4 smoothing. It transformed both query and bank by the frozen R8 OAS whitener and computed Euclidean 1NN distances in that space. No covariance refit, coreset refit, metric interpolation sweep or new training originals were used.

This tests the project's own covariance/KNN combination, not a reproduction of ReConPatch or PaDiM. The OAS estimator used many correlated patches and small shrinkage, with condition numbers above 100k; numerical validity alone does not establish a useful metric.

## Results

| Category | Original CNN KNN | Whitened CNN KNN | CNN+DINO context |
|---|---:|---:|---:|
| sheet_metal | 0.554306 | 0.104522 | 0.621100 |
| wallplugs | 0.472047 | 0.053928 | 0.620293 |
| Macro | **0.513177** | **0.079225** | **0.620696** |

| Subset macro | Original KNN | Whitened KNN | Delta |
|---|---:|---:|---:|
| regular | 0.591299 | 0.124866 | -0.466434 |
| shift | 0.506197 | 0.080814 | -0.425384 |

The primary gate required macro gain >=0.015, worst category change >=-0.02 and nonnegative regular/shift macro changes. All three performance safeguards failed. The fixed bounded composition with the CNN+DINO control was skipped, as registered; no fusion gain, masks or private rank is claimed.

All 264 public image IDs matched their frozen controls. Twelve original CNN/control category/subset scores replayed exactly. Evaluation used saved float32 quarter maps reconstructed to native pixels, the same 512-threshold PRO evaluator, seed0 and 2M negative budget. These are reused public data, two categories and one seed.

## Numerical and normal gates

Both categories passed before any public query. On two normal frames per category, 32 query descriptors against 16 bank rows were compared with float64 direct covariance solves; relative RMS was below **1.7e-7**. Existing Euclidean KNN replay against fp16 source maps remained below **0.000236** relative RMS.

Full-frame validation covered **19 sheet_metal** and **33 wallplugs** normals. Peak allocated GPU memory was **1.245/1.358 GiB**. This establishes metric arithmetic and geometry feasibility, not normal FPR or detection quality. The 22 local targeted tests include an independent nearest-neighbor Mahalanobis comparison; Ruff passed. Local source/identity/replay audit passed; private RGB/map/GT checks ran remotely.

## Resources and next decision

Cap **1.50 USD**, held reservations **1.212568 USD**; completed worker active estimate **0.150995 USD**, failed worker estimate **0**. These estimates exclude controller, startup/build, storage and egress and are not invoices. The root completed and its explicitly identified app was stopped with zero active tasks.

The negative result applies to full pooled whitening of WRN features with this frozen coreset. It does not identify the contribution of individual low-variance directions or establish that another covariance regularizer would improve. Stop metric sweeps on these public outcomes. Prioritize feature/context changes and normal-only feasibility of the larger backbone, with separately registered comparisons.

The [paper-guided development proposal](../docs/21-paper-guided-improvements.md) covers context-restricted retrieval, original-separated feature adaptation and reconstruction. Production src and the frozen baseline remain unchanged. Historical rice reproduction still fails.

Receipts: [result](studies/modal/native-whitened-knn/query-result.json), [audit](studies/modal/native-whitened-knn/artifact-audit.json), [budget](studies/modal/native-whitened-knn/query-budget-ledger.json), [shutdown](studies/modal/native-whitened-knn/query-final-billing-and-apps.json), [protocol](../configs/experiments/modal/native-whitened-knn-v1.json).
