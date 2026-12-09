# Recovery verification record

This 9 December 2026 checkpoint extends the [initial audit](../PROJECT_AUDIT.md). It separates byte availability, functional restoration and numerical qualification; it does not claim a new benchmark run.

## Completed evidence

| Material | Independently checked scope | Evidence limit |
|---|---|---|
| Source `2f48f995` | GitHub checkout, fsck, CLI/research checks; private HF source `604eef76` downloaded with a fresh cache and restored | Source integrity alone does not establish model/data availability |
| CPU environment | 689 tests pass with independent Torch 2.8 CPU, torchvision 0.23 and timm 1.0.30; all 11 hosted jobs pass | Original CUDA/native encoder backend not rerun |
| Two prediction archives | 34,015,209,010 bytes at private HF `5194a635`; full SHA and 8,180 paired files per archive | Existing outputs, not a detector for new images; no new benchmark score |
| Fitted subset | 147 files / 8,911,811,561 bytes plus 76,813 metadata bytes at private HF `82c6be48`; fresh full readback and all three CPU head replays pass | Original indices also reference excluded assets; not a complete original indexed bundle |
| PCA | Eight states / 16 layers; projection and orthogonality invariants on synthetic features | No raw-image encoder replay |
| Normal mining | Eight strict state loads, deterministic CPU repeat and NumPy FP64 comparison below 8e-7 relative error | No A100/H100 parity claim |
| Classic banks | Eight categories / 24 branches; source loaders and full-bank CPU nearest-neighbor references | Vendor encoders not loaded by these bank checks |
| VisA | Pinned external replica matches frozen official whole-TAR SHA and all 12,037 members; outer split CSV alias also matches | Official-host attempt timed out; replica provenance retained |
| MPDD | Pinned third-party ZIP matches all 1,628 frozen member hashes | Mirror is not official and does not replace the authors' license |
| WRN50-2 | Canonical full SHA, strict 320-key state load, synthetic CPU forward and bit-equal repeat | Synthetic input only |
| DINO H+ | Canonical pinned 3,362,084,520-byte file; full SHA and 486 tensor headers/contiguous offsets | No full state allocation or raw-image inference |
| Initial source raw bytes | 4,999 files match historical Git blobs; 1,678 newline variants actually regenerated with initial full SHA | Private exact newline recipes distinguish raw bytes from normalized Git blobs |

Source CI: [run 48210114186](https://github.com/ThanhDatVN/MVTec-Visual-Inspector/actions/runs/48210114186). Complete hashes, revisions and machine-local receipts remain in the owner's private manifest. Source MIT and original dataset/backbone conditions remain separate.

## Approved work still in progress

Tier3 is exactly1,446 objects/8,711,131,963 bytes plus at most8MiB metadata. The separately approved Tier4 is exactly1,200 objects/2,334,444,588 bytes plus at most8MiB metadata. Both use the existing private HF artifact repository and require independent full object/member/alias readback. Neither staging nor a successful commit proves restoration.

Tier3 covers Modal caches and14 original containers. Tier4 closes the older notebook/report-run gap with two original containers/335 members and8,627 aliases. Its native-export context contains a small unchanged BSD-3-Clause tifffile wheel with its license. RGB dataset/fixture images, vendor backbone weights, credentials and the owner curriculum are excluded. Negative results and numeric values remain unchanged.

The complete official AD2 archive and canonical DINO7B checkpoint are still transferring. Their final SHA/member receipts are pending. Preserve local unique assets meanwhile. No paid cloud computation is used for retrieval.

## Exact historical bytes

Four [input-TAR recipes](../reports/studies/project-audit-20261209/tar-recipes/README.md) represent7,973,888,000 original bytes using7,255,896 recipe bytes plus a20,513-byte selection JSON. Local reconstruction matches all four frozen SHA values. An independent GitHub checkout with autocrlf disabled also wrote the315,463,680-byte pilot with its frozen full SHA.

Checkpoint5fbefce exposed Git normalization of five new recovery JSON files. Corrected2f48f995 uses scoped raw-byte attributes and two Git-blob regression checks; the failure remains recorded. Original TARs, workers and contracts were unchanged. Complete remote recovery still requires independently available canonical inputs.

Private source-byte recipes also restore initial raw Windows variants from verified Git history, including one mixed-newline reference document. All1,678 outputs/86,046,141 bytes were actually written and SHA-checked. No historical source file was edited to achieve this.

## Restore tools and limits

All six [Python restore modes](ARCHIVE_RESTORE.md) were exercised with a declared source/PCA/mining/split-CSV smoke manifest. Environment and All each installed fresh dependencies and passed598 tests/5 optional Torch skips at source9a8468a. All means the supplied manifest; Experiment restores recorded inputs without running training.

A later owner-local standalone Python qualification exposed a missing build backend and an All-mode SDK import gap. The minimal-runtime failure is retained; owner-local build tools and the corrected adapter resolve these dependencies. The complete current Torch CPU suite passes 690 tests. A real All run restored source `9646121` from its SHA-checked published HF bundle, installed dependencies, retrieved one private HF metadata file and passed 625 installed-package tests / 5 Torch skips plus CLI checks without original workspace packages. The pinned source checkout and the executing adapter's SHA are recorded separately. This small metadata transport smoke is not full model/data/inference restoration.

Private planners retain original cache names, container bindings and aliases. Full historical/model/dataset manifests require completed independent receipts. A selected-container/member smoke is recorded separately from full historical path expansion. The PowerShell script remains syntax-checked and `NOT_RUN_POLICY_BLOCKED`; Python does not change or bypass that policy. Native7B FP32 weights exceed this laptop's16GB RAM; an altered dtype/backend is not presented as native parity.

Excluded small support, upstream references and RGB fixtures have SHA-checked copies outside OneDrive in the private owner archive. These remain on the same physical device, not independent remote backups. That archive also retains the Vietnamese technique/theory Markdown curriculum and exact restore metadata. Partials are preserved; one201,326,592-byte partial matches the prefix of its full container, whose remote qualification is pending.

**Original assets deleted:0. Bytes reclaimed:0.** Cleanup requires an exact allowlist, restore evidence and explicit owner approval. OneDrive synchronization and the previous rejected block-cache deletion remain constraints; no alternate-tool workaround occurred.
