# Exact reconstruction of historical dataset TARs

These recipes contain original TAR headers/padding, canonical input paths and SHA-256 values. **No dataset member pixels are embedded.** The pilot selection JSON is an exact, separately scanned copy of the original public pilot metadata. Dataset rights/attribution remain separate from the MIT adapter source; see [licensing](../../../../docs/08-licensing-and-attribution.md).

Any absolute path in the historical selection metadata records its original creation context. The restore adapter resolves canonical input files using the repository-relative paths recorded in each recipe; it does not depend on that historical machine path.

All four reconstructions matched their previously frozen whole-archive SHA-256 values by reading the canonical source files again. The315,463,680-byte pilot archive was also written to a new independent destination and matched byte-for-byte. Originals and frozen experiment contracts were preserved.

| Historical artifact | Archive bytes | Canonical dataset members | Additional JSON |
|---|---:|---:|---:|
| `artifacts/modal/pilot-data.tar` | 315,463,680 | 84 | 1 |
| `artifacts/modal/round14-assets/public-data.tar` | 1,161,717,760 | 624 | 0 |
| `artifacts/modal/round16-assets/public-data.tar` | 6,465,423,360 | 1,979 | 0 |
| `artifacts/modal/round60-native-mechanism/normal-only.tar` | 31,283,200 | 8 | 0 |

The four recipes total7,255,896 bytes, excluding this notice and the20,513-byte pilot selection JSON. They represent7,973,888,000 archive bytes. Exact reconstruction depends on the canonical files being available and matching the recorded hashes. It is a restoration mechanism, not evidence that all canonical dataset files have already been independently downloaded.

From a restored repository with the original canonical inputs available:

```powershell
python scripts/archive_tar_recipe.py verify --recipe reports/studies/project-audit-20261209/tar-recipes/round16.json
python scripts/archive_tar_recipe.py restore --recipe reports/studies/project-audit-20261209/tar-recipes/round16.json --output C:\MVTecRestore\round16-public-data.tar
```

The restore destination must be new. Any missing/changed input or final digest mismatch fails; no existing artifact is overwritten or deleted. The adapter deliberately supports uncompressed TAR only. It does not repack source experiments, change selected input identities or silently accept a newly generated archive with a different hash.

The [verification receipt](../tar-reconstruction-verification.json) binds each recipe to its historical archive SHA. These recipes alone authorize no cleanup. Read the owner's separately reviewed cleanup plan before deleting any local archive or dataset.
