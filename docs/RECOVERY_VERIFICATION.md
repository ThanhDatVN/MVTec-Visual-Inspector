# Recovery verification record

Checkpoint: 10 December 2026, Asia/Saigon. The [machine-readable evidence summary](../reports/studies/project-audit-20261209/recovery-completion-20261210.json) closes the approved archival readbacks and scoped functional checks. This work does not produce a new benchmark score.

| Material | Completed independent evidence | Limit |
|---|---|---|
| Runtime source `88fbb5d` | GitHub clone/checkout/fsck, CLI checks, 690 Torch CPU tests, all 11 hosted CI jobs; private HF source bundle independently downloaded and restored | Later documentation publication has its own private pinned receipt |
| Two submission archives, HF `5194a635` | 34,015,209,010 bytes; full SHA and 8,180 paired files / 4,090 identities in each archive | Existing predictions; not inference on new images |
| Fitted Tier2, HF `82c6be48` | 147 files / 8,911,811,561 bytes; fresh full readback; PCA, mining and classic CPU head checks on those bytes | 120 state files plus 27 original indices; excluded fixtures/vendor assets are mapped separately |
| Historical Tier3, HF `54eee347` | 1,446 objects / 8,711,131,963 bytes; 14 original containers; every object, ordered member and declared non-recipe alias checked | Original negative results and numeric values unchanged |
| Legacy Tier4, HF `ffdbfce7` | 1,200 objects / 2,334,444,588 bytes; two original containers / 335 members; every object/member/alias checked | Contains a small original BSD-3-Clause wheel with its license; no RGB dataset or vendor weights published |
| VisA | Pinned replica matches the frozen official whole-TAR SHA and all 12,037 members; outer split CSV alias matches too | Official-host timeout preserved; replica provenance is explicit |
| MPDD | Pinned third-party ZIP matches all 1,628 original member hashes | Mirror does not replace the authors' license |
| MVTec AD2 | Current official complete archive, 32,739,596,982 bytes; all 8,711 frozen members match | Eight generated local fetch markers are separate metadata, not official archive members |
| WRN50-2 | Canonical full SHA; strict 320-key load; synthetic CPU forward and bit-equal repeat | Synthetic input only |
| DINO H+ and 7B | Canonical immutable HF revisions; complete byte count, SHA and safetensors header/offset checks | No full 7B FP32 allocation or raw-image encoder inference |
| Initial raw source bytes | 4,999 original Git-blob matches and 1,678 newline variants actually regenerated with full SHA | Raw Windows bytes and normalized Git blobs remain distinct |
| Current original workspace bytes | 38,948 cleanup-eligible files / 99,404,500,532 bytes fully rehashed on 10 December; all match, stable size/mtime | Tracked source, local-only support and rejected block directory excluded; no deletion permission |
| Golden fixtures | 56 files / 42,007,172 bytes retrieved from existing Modal Volumes against original index SHA; protected owner copies; actual 56-file adapter restore | Not additional HF publication or encoder replay |

The [runtime source CI](https://github.com/ThanhDatVN/MVTec-Visual-Inspector/actions/runs/48221860077) passed all 11 jobs. PCA checks cover eight states / 16 layers and projection/orthogonality invariants. Eight mining heads agree with an independent NumPy FP64 reference below 8e-7 relative error. Classic qualification covers eight categories / 24 branches with full-bank CPU nearest-neighbor references. These are fitted-head checks rather than A100/H100 parity.

## Functional restoration

```mermaid
flowchart LR
  A[Immutable source and artifact revisions] --> B[Independent retrieval and full SHA]
  B --> C[Archive member and original alias checks]
  C --> D[Declared restore manifests]
  D --> E[Actual scoped restores and CPU checks]
  E --> F[Native raw-image GPU replay: NOT_RUN]
```

All six [Python restore modes](ARCHIVE_RESTORE.md) were exercised with explicit scope. Source/environment/model/dataset/experiment/all are manifest operations; Experiment does not execute training and All means the supplied manifest. The combined approved-HF manifest validates 11,892 assets and 4,820 member bindings; it was not fully expanded into a new directory.

Actual historical and legacy container restores exercised their declared members and aliases through the public adapter. Dataset/vendor qualification validated complete manifests and extracted nine selected members across three datasets, plus a 40-byte generated vendor reference pointer. Full archive/member SHA verification is broader than this selected extraction smoke; neither establishes native detector inference.

The first combined planner exposed 32 verified baseline-container members without explicit extraction destinations. All 32 were subsequently bound, actually extracted from the independent readbacks and SHA checked; the initial KeyError receipt is preserved. A separate portable destination-rebinding check validated all 11,892 assets and 9,097 local aliases without changing payload/member hashes, remote revisions or experiment entries. Its successful All plan created no destination and downloaded nothing.

A standalone owner-local Python All run installed dependencies, restored source `9646121` from a SHA-checked published bundle and retrieved one real private HF metadata file. Its 625 installed-package tests / five optional Torch skips and CLI checks passed without workspace packages. The executing adapter SHA is recorded separately from that source checkout. An initial missing build backend and an All-mode SDK import failure were preserved, then corrected. This small transport/environment smoke is not full model/data restoration.

## Exact historical byte recovery

Four [TAR recipes](../reports/studies/project-audit-20261209/tar-recipes/README.md) reproduce 7,973,888,000 original bytes. Every canonical input is bound to independently retrieved dataset-member SHA; recipe and auxiliary JSON bytes are checked against an independent published Git checkout. All four full reconstruction streams match their frozen archive SHA. The earlier independent pilot also wrote 315,463,680 bytes and matched its full SHA. The original input TARs were not reuploaded or described as remote object downloads.

A new 201,326,592-byte partial was actually reconstructed from the independently retrieved Tier3 parent container and matched the original partial SHA. Private raw-source newline recipes preserve 1,678 initial variants / 86,046,141 bytes, including one mixed-newline document.

Checkpoint `5fbefce` exposed normalization of five new recovery JSON files. Scoped raw-byte attributes and Git-blob regression checks corrected that gap; the failed checkpoint remains recorded. Historical numerical workers, contracts, input TARs and unsuccessful results were not rewritten.

## Retention, access and remaining gates

The private artifact manifest now has 55,692 rows and zero `REMOTE_UNVERIFIED` rows. This means each inventoried item has an explicit checked retention/recovery route; **protected local-only evidence is still local-only**, not an independent remote backup. Small upstream/support files, RGB fixtures and private learning notes excluded from publication remain SHA-checked in the owner archive outside Git and OneDrive, on the same physical laptop. The Vietnamese curriculum remains a private theory-focused Markdown course.

Small pinned metadata, portable Python/build tools, original-byte recipes, licenses and restore manifests are retained outside disposable download directories. Future moving/restoration must rebind destination-specific local aliases. Authentication remains separate; no credentials or signed URLs are included in source or payloads.

Native A100/H100 raw-image replay is `NOT_RUN`; the archival task starts no paid cloud computation. The PowerShell restore script remains syntax-checked and `NOT_RUN_POLICY_BLOCKED`. Seven-billion-parameter FP32 weights exceed this laptop's 16 GB RAM; another dtype/backend is not presented as native parity.

**Original assets deleted: 0. Actual bytes reclaimed: 0.** The owner approved the exact236,842,779,113-byte cleanup proposal on10 December2026. Automatic command review rejected the native PowerShell cleanup before process creation, reporting `blocked by policy`. Authorization is recorded; execution remains blocked. OneDrive synchronization was included in the reviewed plan. The earlier17GB block-cache rejection remains a separate exclusion. Neither decision was bypassed through another tool or language.
