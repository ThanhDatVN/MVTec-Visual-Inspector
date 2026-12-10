# Pinned archive restoration

[`scripts/archive_restore.py`](../scripts/archive_restore.py) restores source and explicitly indexed assets into a **new destination**. It does not start Modal containers, fit models, run benchmark submissions or delete files. Use Python 3.11 or later and authenticate separately for private services.

The [dated recovery record](RECOVERY_VERIFICATION.md) distinguishes completed readbacks, CPU arithmetic checks, pending transfers and native inference that has not run. Use its evidence limits with the private immutable receipts.

| Mode | Operation | What a successful receipt establishes |
|---|---|---|
| `source` | Clone the fixed public GitHub repository or a SHA-checked local Git bundle; detach at a complete commit SHA; run Git fsck | Source revision and Git object integrity |
| `environment` | Source restore followed by a separate CPU dependency directory | Dependencies installed; tests still need to run in that environment |
| `model` | Restore the manifest's model assets | Full byte count and SHA for each selected file; no encoder/backend qualification implied |
| `dataset` | Restore declared dataset assets; optionally extract only pinned TAR/ZIP members | Archive and selected member hashes; omitted members are outside the declared scope |
| `experiment` | Restore one recorded source revision and its explicitly listed assets | Availability of the declared inputs; no training or inference execution |
| `all` | Source, CPU dependencies and every asset in the supplied manifest | Coverage of that manifest, which must be audited for completeness |

Start with a plan. This validates paths and immutable references without creating the destination or contacting a remote service:

```powershell
python scripts/archive_restore.py --mode model --manifest C:\PrivateArchive\model-manifest.json --destination C:\MVTecRestore\model --plan-only
```

Omit `--plan-only` to perform the selected restoration. For source-only restoration, supply `--revision <complete-40-character-SHA>` instead of a manifest. A local `--source-bundle` also requires its `--bundle-sha256`. Consult the latest independently verified publication receipt for the source SHA; an older default branch is not the research checkpoint.

All mode uses its newly installed dependency directory when retrieving assets, so a clean launching interpreter does not need a preinstalled service SDK. A fresh-interpreter regression covers this case. Environment mode installs dependencies without running tests; its successful installation receipt is separate from subsequent package/CLI qualification.

The owner's operational manifests remain outside Git. A minimal synthetic example illustrates the format without publishing private model inventories:

```json
{
  "schema": 1,
  "assets": [{
    "path": "model/example.bin",
    "bytes": 3,
    "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    "groups": ["model"],
    "source": {"kind": "local", "local_path": "C:/PrivateArchive/example.bin"}
  }]
}
```

Supported sources are local files, canonical HTTPS addresses, HF repository files pinned to immutable commits and existing Modal Volume reads. For HF, specify `repo_id`, `repo_type`, `revision` and `filename`. For Modal, specify `volume` and `remote_path`, then select the correct account through the existing authenticated launcher/profile before running. A multi-account inventory must be restored in the appropriate account context or first backed up to an approved owner repository. Never put access tokens or signed URLs into a manifest.

Source is restored under `destination/source`; asset paths are relative to `destination`. This staging layout deliberately keeps downloaded assets separate from the checked-out source. Use explicit data/cache/bundle paths when resuming a command. Frozen Modal workers still require their original declared mount layout and numerical backend; downloading a manifest does not create those mounts, run inference or relax their assertions.

A manifest's `source.local_path` is a literal input path. Changing `--destination` does not rewrite those inputs. Regenerate the plan or explicitly rebind aliases that refer to its previous destination; keep external owner-local inputs separate and preserve payload hashes, remote revisions and recorded experiment entries. The private combined-manifest qualification checked 9,097 such aliases at a new destination and validated the complete All plan without downloading or creating the destination.

Dataset archives can declare `archive_format` (`tar` or `zip`) and a `members` list containing each exact `archive_path`, destination `path`, `bytes` and `sha256`. Unknown members are not extracted. Missing members, links, unsafe paths, duplicate names and hash mismatches fail the operation. Source files and unsuccessful readbacks are retained for inspection. HF staging is retained too; reserve space for both staging and restored copies.

If the native HF transfer client stalls, the SDK supports setting `HF_HUB_DISABLE_XET=1` before starting Python to use its HTTP alternative. See the [official environment-variable reference](https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables#hfhubdisablexet). Keep partials and verify the final full SHA regardless of transport. Current Xet releases no longer use the legacy download chunk-cache/concurrency variables; recording such a flag is not proof of cache isolation. Independent readback paths, immutable revisions and actual byte hashes provide that evidence.

Read [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) before interpreting a pass. Artifact retrieval, fitted-head arithmetic, cached-map fusion and new raw-image inference are different evidence levels. The original numerical workers and their backend assertions remain authoritative for native replay. A CPU restoration pass does not replace the original A100/H100 arithmetic qualification.

The private PowerShell restore script retains its historical syntax-only verification status on the current machine, whose execution policy blocked it. The Python adapter is a separately tested implementation and does not change that policy or retroactively turn the PowerShell attempt into a pass.

Four historical input TARs can also be reconstructed **with their original whole-file SHA**, using [small metadata recipes](../reports/studies/project-audit-20261209/tar-recipes/README.md) and the canonical dataset files. This preserves source-byte contracts without copying dataset pixels into Git. The separate TAR adapter refuses changed inputs and existing outputs; a successful recipe check is not permission to delete the original dataset or archive.

Recipe JSON and its auxiliary selection JSON retain raw bytes through a narrowly scoped `.gitattributes` rule. Tests compare both working files and actual Git-index blobs with the frozen receipt. The initial5fbefce checkpoint exposed a line-ending normalization gap in these new recovery files; the subsequent correction restores their original bytes without changing historical TARs, numerical workers or model states. Source-bundle integrity and functional recipe fidelity are recorded separately.
