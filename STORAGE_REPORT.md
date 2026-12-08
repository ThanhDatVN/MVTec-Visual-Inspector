# Storage report — inventory snapshot of 8 December 2026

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
| Source, configuration, cleaned notebooks, metrics and English guides | Existing GitHub research branch | Starting source verified; archival candidate pending review |
| Source Git bundles | Existing private HF source-backup dataset | Older bundle independently restored; current candidate not uploaded |
| Frozen prediction archives | Proposed separate private HF artifact dataset | Two-file first tier planned, not created/uploaded |
| Dataset pixels and vendor weights | Original licensed sources; private backup only after rights/quota review | Local or external copies retained; full restoration unverified |
| Feature caches, fitted parameters and unique study assets | Private content-addressed archive in a later reviewed tier | Manifested locally; do not delete |
| Owner learning notes, full path/hash inventories, access and restore receipts | Owner-profile archive outside OneDrive and Git | Created locally; not a separate physical-device backup |

The [publication plan](PUBLICATION_PLAN.md) keeps the first private upload small enough to review. Archiving all 97.909 GB of unique content could approach the account's free private-storage limit; actual remaining account quota is unverified. No paid upgrade is authorized by this archival task.

**Actual bytes reclaimed: 0.** No original assets have been deleted. Final remaining disk usage must be measured again after any separately authorized cleanup; subtracting a dry-run estimate from this snapshot would not be an actual measurement.
