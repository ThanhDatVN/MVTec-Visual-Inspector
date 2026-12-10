# Evaluation guide

Image AUROC evaluates ordering of image scores. ClassF1 evaluates image-level decisions. SegF1 evaluates binary localization decisions. AU-PRO averages overlap per connected defect region while sweeping thresholds over a constrained false-positive range. The implementation includes normal-image background pixels in the negative population and reports the integration limit explicitly.

MVTec AD2 uses AU-PRO@0.05; a classic AU-PRO@0.30 value must not be placed in that column. The normalized local metric is0–1, whereas the server table displays points out of100. For example,0.701666 is70.1666 points, not0.701666 server points.

The operating threshold is a separate question from score ranking. `Threshold.apply` uses strict `>`; changing it to `>=` can flag all tied normal scores. A calibration set of `n` normal images cannot resolve an arbitrary1% target: the finest rank-based rate is1/(n+1). The code records whether a target was relaxed or unattainable instead of silently claiming it was met.

```powershell
python -m pytest tests/metrics/test_aupro.py -q
inspector results
```

Use the shared evaluator and its recorded sampling parameters for a new run. Maintain native geometry, smoothing units and deterministic sampling. Paired resampling across multiple captures of an object must use the object as the independent unit. Do not manufacture confidence intervals from the six aggregate server means.

Every new supplier must replay its incumbent before candidate quality is read. The native research protocol also checks F32/F16 metric differences and original mask SHA/counts. Source-byte parity, numerical parity and quality eligibility are different checks; all may matter.

The accepted archive passed structural/readback checks before the owner uploaded it. Server feedback then reported71.47/70.32 AU-PRO. Upload duration is not inference runtime, and the server's n/a memory/runtime fields are not zero measurements. The latest [results](RESULTS.md) distinguish public development, seed confirmation, archive validation and server evaluation.
