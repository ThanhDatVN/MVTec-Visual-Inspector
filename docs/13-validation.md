# 13 — Implementation validation

[Documentation](README.md) · [Development checks](../CONTRIBUTING.md) ·
[Evaluation apparatus](../reports/01-evaluation-apparatus.md)

## Evaluation checks

Procedural fixtures provide known labels, masks, and predictions. Tests cover image/pixel
metric conventions, AU-PRO reference agreement, map geometry, rank calibration, tied scores,
and leakage guards. Random, perfect, and inverted predictions check the evaluator independently
of the detector.

PatchCore reference tests compare identical descriptors and banks with pinned anomalib
scoring and k-center selection. These checks isolate numerical agreement from differences
in pretrained weights, feature pooling, candidate selection, or preprocessing.

## Historical finding identifiers

Code and reports cite F01–F12 from the implementation review. The table identifies the issue
and the corresponding implemented check or documented correction.

| ID | Issue | Validation or correction |
|---|---|---|
| F01 | Rank threshold and tie behavior | Conservative rank, strict comparison, finite-sample and tied-score tests |
| F02 | Neighbour settings not affecting scores | Separate patch reduction/neighbour and reweighting settings; unequal-distance test cases |
| F03 | Image-score reweighting differed from the reference | Agreement with pinned scoring on identical tensors |
| F04 | Run identity omitted effective settings | Resolved specification plus implementation identity; resume and configuration-change tests |
| F05 | CLI execution path was inconsistent | Shared runner and CLI fixture/audit checks |
| F06 | Non-square autoencoder inputs changed extent | Reconstruction geometry and training-step regression tests |
| F07 | Feature storage grew with all training patches | Per-image candidate sampling and chunked distance operations |
| F08 | Different coreset settings produced the same effective bank | Candidate/requested/effective bank sizes retained in results |
| F09 | Clean and corrupted metrics used different populations | Common evaluator and native-geometry checks |
| F10 | Statistical method labels did not match execution | Named comparison methods and recorded resampling settings |
| F11 | Local installation did not establish portable execution | Declared dependency groups, fresh CI environments, model CPU tests, and wheel build |
| F12 | Conclusions exceeded the evidence | Development/confirmation labels, uncertainty, and explicit source attribution |

The original exploratory records remain labelled in
[`reports/archive/`](../reports/archive/README.md). Subsequent reports identify the corrected
protocol and implementation used for each experiment.

## Notebook and artifact checks

Notebook tests enforce valid structure, compilable Python cells, clean outputs, and exact
regeneration from the builder. Exported detector metadata contains the fitted settings and
calibrated threshold. Registry tests distinguish complete runs, failed runs, and missing
prediction artifacts.

## Running checks

```bash
python -m ruff check src tests
python -m mypy src/inspector
python -m pytest -q
python -m pytest tests/test_license_guard.py -q --noconftest
```

Deep-model tests require the torch extra. Tests marked `slow` may download pretrained weights
or perform fitting. CI runs the model CPU checks without those downloads.
