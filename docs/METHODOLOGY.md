# Methodology and evidence boundaries

This is normal-only model fitting, rather than supervised training on real defect labels. Frozen visual features are fitted or indexed with normal training images. Validation normals supply operating thresholds and scale statistics. Procedural defects are used in explicitly identified research heads and diagnostics. Public anomaly labels have also been used for development and method selection; therefore this is not a claim that all hyperparameters were selected without labeled development feedback.

The project fixes the comparison before candidate evaluation: the data roles, random seed, model capacity, feature geometry, metric implementation, controls, acceptance gates and selection rule. A candidate must improve the relevant macro metric while respecting category and regular/shift safeguards. More capacity or a better component score does not automatically establish utility in the complete fusion.

The accepted research formula is globally fixed across eight categories and uses deployment seed0. Additional seeds1/2 check stability of the same composition. They are not an ensemble and were not used to select a best seed or category-specific routing. The public set of1,084 originals has been reused repeatedly and remains development evidence.

Historical v1/v6 and the newer ungated submission have already received benchmark feedback. Subsequent work cannot call those private splits completely unseen. New experiments should use public/normal mechanisms, lock their protocol prospectively, preserve feedback history, and report the result of the locked submission. No private ground-truth labels were accessed.

Distinguish four statements: **measured** results have a run/receipt and defined scale; **inferences** explain patterns but need an independent test; **unknowns** remain unknown when no per-category or uncertainty data exist; **proposals** are not completed experiments. The registry retains these distinctions instead of turning every `passed` field into a quality success.

For example, the native directed-ridge pilot improves aggregate utility but fails its worst-category safeguard. The nonlinear and RGB-refinement families also fail their declared utility gates. These are informative negative results. They are not evidence that all cross-layer predictors or feature-guided graphs must fail.

See the [experiment index](EXPERIMENTS.md), [recorded results](RESULTS.md), and [limitations](LIMITATIONS.md). The detailed historical contracts remain authoritative for each comparison.
