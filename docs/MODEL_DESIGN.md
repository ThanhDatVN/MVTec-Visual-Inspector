# Model design and trade-offs

**PatchCore.** Normal patch descriptors are stored in a bounded bank. Greedy k-center selection preserves coverage of normal appearance; chunked nearest-neighbor search controls memory. `patch_neighbors` and `patch_reduction` are separate, tested choices. The implementation records requested versus effective bank sizes, because a candidate-pool cap can make nominally different settings identical.

**Tiled DINO retrieval.** Frozen visual features retain fine spatial evidence by tiling high-resolution images. Overlaps, resizing, feature grids and native map reconstruction are methodological choices. A raw backbone name is insufficient to reproduce them. The v6 service-era method combines DINO/native-CNN maps with a learned small map head and a strong, separately selected mask rule.

**Native7B PCA residuals.** The later research track fits a normal feature subspace and scores reconstruction residuals. Coefficients, numerical conventions and normal calibration statistics are preserved together. A dimensionality reduction fitted from test features would violate the intended fitting roles.

**Normal hard-mining reconstruction.** A normal-trained pointwise decoder supplies complementary reconstruction evidence. The accepted mining-only lineage is separate from the later directed/nonlinear pilots that failed utility safeguards. Do not substitute those pilot checkpoints into the accepted recipe simply because their normal numerical gates pass.

**Global composition.** With `B` the max of normalized DINO/native-CNN maps, the accepted score is:

```text
B + 0.1 * (clip(PCA - 1, 0, 3) + clip((HM - q95) / width, 0, 10))
```

`server_ungated_recipe.selected` delegates to the frozen support-gate evaluator. No category-specific switching or best-seed selection is introduced. The binary-mask branch is preserved across the hard-gate/ungated ablation, which explains why that change targets AU-PRO rather than automatically improving F1.

The accepted formula is not a claim that adding arbitrary suppliers is safe. Matched rank/locality and direction studies show component improvements can disappear in actual fusion or violate a category safeguard. See [methodology](METHODOLOGY.md) and [negative results](ERROR_ANALYSIS.md). Native7B research is not exposed as a ready-made `inspector serve` artifact; [deployment](DEPLOYMENT.md) defines that boundary.
