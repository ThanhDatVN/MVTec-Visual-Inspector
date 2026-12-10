# Reproducibility levels

Restoring source, replaying metrics, reproducing inference and repeating expensive training are separate tasks.

For the current additive restore adapter and its explicitly scoped modes, see [Pinned archive restoration](ARCHIVE_RESTORE.md). Owner manifests and asset access remain private; do not infer complete model/data coverage from a source-only restore.

| Level | Required assets | Acceptance evidence |
|---|---|---|
| Source and CPU smoke | Pinned Git revision, Python3.11/3.12, core/dev dependencies | Fresh clone, `git fsck`, CLI fixtures/audit and relevant tests |
| Result/figure replay | Stored metric tables and aggregate snapshots | Same displayed values, deterministic calculations and report checks |
| Inference replay | Qualified weights/banks/PCA coefficients/calibration, exact feature backend and input hashes | Normal/public parity, masks and native/F16 safeguards |
| Training repeat | Exact normal roles, seed, optimizer/mining schedule and runtime/hardware | Matched repeat checks, including declared numerical tolerances |

The existing default GitHub branch is not the latest research revision. Until publication standardizes that entry point, restore the verified research commit explicitly rather than assuming a default clone has current evidence:

```powershell
git clone https://github.com/ThanhDatVN/MVTec-Visual-Inspector.git
cd MVTec-Visual-Inspector
git checkout --detach 548d25c199ef8729e8834140f1f9d6535313e9b4
```

This published revision includes the archival guide and repaired research test discovery. All11 hosted CI jobs passed, including Linux/Windows Python3.10–3.12, Torch CPU and the SDK research profile. The initial archival snapshot7b29a58 was also independently cloned and passed598 CPU research tests, with5 Torch-module skips; the same profile passed after the discovery repair. Source-only HF backup revisions and prediction-archive revisions are pinned separately in publication receipts. Restoring source does not establish full model/data/inference recovery.

The historical `requirements-lock.txt` describes an observed Windows/CUDA environment; it is not a universal lock for every Modal study or operating system. Read each frozen image/payload version for native research. The original local `.venv` has a recorded binary-loading issue; an independent clean CPU check is more informative than reusing it.

Frozen payload bindings may depend on exact source or metadata bytes. `.gitattributes` preserves selected raw CRLF records and LF workers. Do not mass-normalize those files. The runner's implementation identity normalizes ordinary package source line endings for a different purpose; it does not waive a frozen worker byte check.

Private artifact manifests and restore credentials stay outside Git. A Git bundle of source does not contain trained models or prediction archives. Unknown remote availability, missing license access, or a checksum mismatch must stop that artifact's restoration and forbid deleting its only local copy.
