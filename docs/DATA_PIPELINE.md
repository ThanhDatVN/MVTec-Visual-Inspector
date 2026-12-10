# Data pipeline

The dataset adapter builds an index of samples and roles. The index carries native identities and labels where permitted; fit routines are not allowed to silently consume a test split. `AnomalyModel.fit` centralizes that invariant instead of relying on every subclass to remember it.

An experiment follows: resolve configuration; index and verify splits; construct `RunSpec`; fit on training normals; score validation/test images; calibrate from the authorized source; restore native geometry; stream metrics; persist identity, timings and results. `runner.Registry` reuses completed runs by their resolved identity rather than a human-readable notebook label.

Feature maps are smaller than original images. `RawPrediction` stores the raw map plus input/native sizes so later studies can compare postprocessing without refitting. This saves space, but the interpolation and smoothing implementation become part of the method. Smoothing sigma is specified in input-image pixels. Width/height tuples and array height/width ordering must be handled explicitly.

For native research, private component packs are restored only from qualified backends. The final CPU renderer applies the frozen global composition and produces finite float16 TIFF maps plus binary PNG masks in the required native geometry. The official checker tests structure; per-member SHA, whole-archive SHA and render provenance bind the result to the inputs and public qualification.

The structure check does not measure private accuracy. A valid archive can still be a weak model. Conversely, a strong public metric does not excuse a missing output or a mismatched input hash.

Start with synthetic data, not a downloaded benchmark:

```powershell
inspector fixtures --out data/synthetic
inspector audit -c configs/data/synth_strip.yaml --data-root data/synthetic --write-manifests artifacts/synthetic-manifests
```

These commands use procedural fixtures and do not start cloud jobs. For new data, audit the layout and split identities before inference. Record every transformation and avoid computing test-dependent normalizers. See [evaluation](EVALUATION_GUIDE.md) for sampling and metric conventions.
