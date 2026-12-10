# Storage report — inventory snapshot of 8 December 2026

For later completed and pending work, use the [current recovery record](docs/RECOVERY_VERIFICATION.md). Totals below remain the initial snapshot; no cleanup has occurred.

Units below are decimal bytes/GB. The starting workspace contains **131,305,244,033 logical bytes** (131.305 GB). The Windows compressed-size API reported 131,304,746,855 bytes after file-identity deduplication. This is an estimate, not a promise of physical disk space recovered by deletion, particularly in a synchronized OneDrive directory.

| Workspace component | Logical bytes | Retention reason |
|---|---:|---|
| artifacts | 84,515,647,282 | Unique research caches, two native archives, runtime and download blocks |
| data | 38,420,430,033 | Dataset and processed-data copies; exact remote recovery unverified |
| .venv | 5,082,410,567 | Re-creatable environment, but binary-loading issues and separate dependency profiles must be documented |
| reports | 2,341,439,087 | Source evidence, metrics, study outputs; not all are suitable for public Git |
| notebooks | 769,149,112 | Includes ignored local executions; tracked notebooks are cleaned |
| .mypy_cache | 63,914,213 | Project-specific regeneratable cache |
| .venv-modal | 61,855,922 | Optional SDK environment |
| .git | 36,190,784 | Local source/history, including pending work |

Smaller components remain in the private `FILE_INVENTORY.csv`; the table does not sum to the entire workspace. New documentation and verification outputs created after this snapshot are additional bytes.

## Content hashes and duplicates

The private `ARTIFACT_MANIFEST.csv` covers **55,484 files**, 99,917,410,925 bytes read, **97,908,646,945 unique-content bytes** and **2,008,763,980 duplicate-content bytes**, with zero hash failures. Runtime environments, credentials, Git internals, download blocks and report-render caches were excluded from that content pass. A duplicate hash is evidence of equal content, not permission to remove either path: provenance and restoration may depend on both names.

The two frozen native submission archives contain 34,015,209,010 bytes in total. Their SHA-256 values were rechecked locally and match the recorded cloud/readback identities. Another 17,121,118,621 bytes are retained as the newest archive's 2,041 download blocks. These blocks are not counted again in the content manifest. A previous automatic approval review rejected deletion of that block directory; no deletion or alternate-tool workaround was performed.

## Allocation proposal

| Material | Destination | Current state |
|---|---|---|
| Source, configuration, cleaned notebooks, metrics and English guides | Existing GitHub research branch | Approved archival source published and independently restored; all11 CI jobs pass at548d25c |
| Source Git bundles | Existing private HF source-backup dataset | Approved7b29a58 source downloaded/SHA/restored at HF6650b0a; later checkpoints have separate latest receipts |
| Frozen prediction archives | Separate private HF artifact dataset | Both files at HF5194a635 independently downloaded/full-SHA/structure verified; no deletion authorized |
| Dataset pixels and vendor weights | Original licensed sources; private backup only after rights/quota review | Local or external copies retained; full restoration unverified |
| Feature caches, fitted parameters and unique study assets | Private content-addressed archive in a later reviewed tier | Manifested locally; do not delete |
| Owner learning notes, full path/hash inventories, access and restore receipts | Owner-profile archive outside OneDrive and Git | Created locally; not a separate physical-device backup |

The approved [publication plan](PUBLICATION_PLAN.md) was executed for the first private tier. Before upload, authenticated owned-private-repository usage was58,166,919 bytes with no owned buckets, leaving sufficient headroom under the conservative100GB free policy for the34.015GB payload. Archiving every remaining unique asset still requires a new rights/role/quota review. No paid upgrade is authorized.

**Actual bytes reclaimed: 0.** No original assets have been deleted. Final remaining disk usage must be measured again after any separately authorized cleanup; subtracting a dry-run estimate from this snapshot would not be an actual measurement.

## Recovery checkpoint: 10 December 2026

The original table is an 8 December snapshot. All four approved HF artifact tiers now pass independent byte/member checks. The current private manifest has 55,692 rows with zero `REMOTE_UNVERIFIED`; protected local-only evidence is explicitly not a remote backup. Canonical AD2/VisA/MPDD and DINO7B/H+/WRN byte recovery pass with the provenance and scope in the [recovery record](docs/RECOVERY_VERIFICATION.md).

Independent readbacks add large local copies; they are not reclaimed space. The two private HF project repositories exposed 54,191,029,835 logical bytes at the preceding source checkpoint, with conservative source-history headroom separately reserved. Visible file sums are not account-wide billable usage or a deduplicated history measurement. No paid upgrade was used. A final source-only bundle is covered by the existing bounded reserve; no new artifact tier is implied.

**Actual bytes reclaimed: 0. Original assets deleted: 0.** The exact forthcoming cleanup proposal must distinguish workspace files, task-owned readbacks, protected owner evidence and the previously rejected block directory. It cannot include shared caches, credentials, tracked source or a broad workspace/artifacts parent. OneDrive effects and current disk measurements must be assessed before any separately approved deletion.

The owner subsequently approved the exact proposal of236,842,779,113 logical bytes (38,948 checked original files plus12 explicit directories). Its native PowerShell execution was rejected before process creation by automatic command review, with reason `blocked by policy`. No deletion or space reclamation occurred. The approved logical total is a proposal size, not measured recovered space; approval is retained and does not need to be requested again for the same unchanged payload.
