# Publication plan for owner review

Current9 December checkpoint: first-tier archives and Tier2 fitted states are independently verified. Tier3 and separately reviewed Tier4 are approved and in progress. Their upload/readback status remains distinct. See the [recovery record](docs/RECOVERY_VERIFICATION.md); the first-tier completion statement below does not claim later tiers are complete.

**Status: APPROVED PAYLOAD PUBLISHED AND INDEPENDENTLY VERIFIED.** The owner approved this plan on 8 December 2026. Verification of both prediction archives completed on 9 December 2026 (Asia/Saigon). Cleanup remains a separate, unapproved decision.

The source candidate `7b29a5879e66f19f0ae2aef1c2c9c169b6871a80` is on GitHub and its private HF source backup at revision `6650b0a84d712547a85a06206cf8510b3a889f91` was downloaded, SHA-checked and restored. Research-test discovery was repaired at `548d25c`, with all 11 hosted CI jobs passing. Both frozen archives at private HF revision `5194a6359bf50aa0b2ef628363a3c0be6ae40f21` were downloaded with a fresh cache, matched to the approved full SHA-256 values, and checked for 8,180 paired map/mask files each. See the [publication receipt](reports/studies/project-audit-20261208/publication-verification.json). Subsequent source checkpoints are pinned separately by the private source-bundle receipts and HF `latest.json`.

## Proposed first publication tier

| Destination | Visibility | Exact content / operation | Expected payload |
|---|---|---|---|
| [Existing GitHub repository](https://github.com/ThanhDatVN/MVTec-Visual-Inspector), branch `research/modal-improvements-20261202` | Existing public visibility preserved | Ordinary additive commit(s): English guide/audit documents, three local inventory/security/catalog utilities, registry/source index, nine optional-SDK test guards, CPU research CI and front-page links | A few MB of new text; exact staged-byte receipt attached before approval |
| [Existing HF source backup](https://huggingface.co/datasets/Datk4/MVTec-Visual-Inspector-research-backup) | Private | New source-only Git bundle of the approved candidate plus pinned manifest/README; retain older snapshots | Roughly 20–40 MB; actual bundle bytes/SHA recorded before upload |
| Proposed `Datk4/MVTec-Visual-Inspector-artifacts` dataset repository on HF | **Private from creation** | Only the two frozen prediction archives in the table below, their checksum manifest and sanitized provenance/retention notice | Exactly **34,015,209,010 archive bytes**, plus small text metadata |

No force-push, history rewrite, default-branch change, release tag, repository visibility change, live Space, endpoint or paid compute is included. GitHub's current `main` remains older than the research branch; the reader instructions explicitly pin the verified research revision.

## Frozen private payload

| Repository-relative local source | Bytes | SHA-256 |
|---|---:|---|
| `artifacts/submissions/mvi-ad2-global-sum10-ungated-seed0-20261208/mvi-ad2-global-sum10-ungated-seed0-20261208.tar.gz` | 17,121,118,621 | `b313e1369fdb19df4e6af1487d5347a3be6c9edc79b0bb315a17510f4449f468` |
| `artifacts/submissions/mvi-ad2-global-sum10-seed0-20261207/mvi-ad2-global-sum10-seed0-20261207.tar.gz` | 16,894,090,389 | `2525e75b62ff752ff012092acf209e787b8aed1fd6e94b971b199f9f0c6bc53e` |

Proposed remote names are `submissions/<same archive filename>`. These contain benchmark predictions and must remain private. They are not trained detectors and cannot regenerate predictions for new input images. The repository card must state research-backup purpose, applicable dataset restrictions, and that the source MIT license does not grant redistribution rights to these assets. Do not assign an open dataset license to them.

## Excluded from this tier

Never upload credentials, `.env`, encrypted credential containers, the personal Vietnamese curriculum, full machine-path inventories, signed URLs or third-party account details. Do not add dataset pixels, raw anomaly maps, prediction archives, fitted binary caches or vendor weights to Git/Git LFS. No private labels are available for upload.

Raw datasets, other feature caches and fitted-model assets are **not approved for the first HF tier**. Their 55,484-file inventory is too heterogeneous for automatic redistribution. A second tier requires identifying each fitted parameter's role and license, deduplicating without losing path/provenance mapping, checking actual account quota and preparing its own payload list. Preserve these local assets meanwhile. Remote-only private Modal volumes remain outside this local inventory.

## Cost, rights and verification

[HF's storage policy](https://huggingface.co/docs/hub/en/storage-limits), checked 8 December 2026, lists 100 GB private storage for free users. The authenticated account is not PRO; its total remaining quota is **UNVERIFIED**. Check the account's actual availability before upload; stop if a paid change is needed. No paid service or upgrade is part of this plan. Full readback of tier one transfers approximately another 34 GB and needs separate local disk space; upload duration is not yet measured.

The existing MIT source license stays intact. Dataset/model terms remain separate; archive access stays private. Any asset whose backup rights cannot be established is held locally and excluded rather than silently relicensed.

After approval: commit in coherent groups, push normally, independently clone the exact new Git commit and run appropriate checks; upload pinned source bundle and private archives; retrieve each intended HF revision into an independent readback location; compare full SHA-256 and native archive structure; update the artifact manifest with actual URLs, revision and restore evidence. A successful upload response alone is insufficient. Only then prepare a separately approved exact cleanup action.

The public `reports/studies/project-audit-20261208/candidate-verification.json` records the candidate checks. The private archive's `MANIFEST/source-bundle-receipt.json` pins the final local commit, bundle SHA/bytes and complete staged-publication file list. It is a local verification receipt, not proof of remote publication. **This plan does not authorize any deletion.**

## Approved second tier: minimal fitted states

On9 December2026 the owner separately approved147 exact fitted-state/provenance files totaling8,911,811,561 bytes, plus at most128KiB of manifest/card/license text, in the existing **private** HF artifact repository. The immutable private payload-list SHA is `e7dd7980ada6f14bce7362c0bbbb1b87803f5890c06b4645ecd8c14326a615e2`. It contains120 PCA/mining/classic state files and27 original root/category indices; no vendor backbones, dataset pixels or additional prediction maps/masks are included. Original indices also reference excluded assets, so this must be described as a minimal subset rather than a complete historical indexed bundle.

The authenticated preflight measured34,116,483,840 existing private logical bytes; the conservative post-payload total is43,028,295,401 bytes plus the bounded text allowance, below100GB without a paid upgrade. Upload only after each full local SHA passes. Preserve the source MIT license and applicable MVTec AD2/DINOv3 conditions separately; keep the destination private. Independently retrieve the final immutable revision and verify every file before changing its remote-verification status. **Approval covers this publication only; cleanup and paid cloud inference remain unauthorized.**

Tier2 was uploaded at private HF revision `82c6be48ef4385e8533cd7aa4654a5b8dab0cfe7`, with76,813 metadata bytes. Independent fresh readback is a separate acceptance step and was still running at this checkpoint.

## Approved third tier: historical research caches

The owner separately approved1,446 unique objects/8,711,131,963 bytes plus at most8MiB metadata on9 December2026, under `historical/` in the same private artifact repository. The approved private payload-list SHA is `af159b6f382e8e279c1a41b51f8e4f0356457e6a813474989fc8bf4e527ba5c5`. It preserves14 original cache containers and unique older fitted states, feature/map caches and numerical metadata, including negative experiments. Grayscale prediction masks are included; original dataset RGB and vendor backbone checkpoints are excluded.

Container-member hashes and5,262 path/recipe mappings preserve original identities without uploading duplicate extracted files. Four canonical-input TARs instead use exact source recipes with no dataset member pixels. Static review found no object/string arrays in4,539 selected NPZ archives/11,924 array headers; no method-quality filter was applied. Unselected support/partial files remain local and must not be treated as remotely backed up by this tier.

The new authenticated preflight measured43,049,659,120 private logical bytes; payload plus the full metadata allowance yields51,769,179,691 bytes, before any later small source checkpoint. Keep the repository private, preserve existing revisions and original data/backbone conditions, and independently download/verify every object and container member. This new publication approval also authorizes neither deletion nor paid compute.

## Approved fourth tier: earlier notebook/report evidence

The owner approved1,200 objects/2,334,444,588 bytes plus at most8MiB metadata under `legacy/` in the same private HF artifact repository. Approved payload-list SHA: `d13531d26a0e272a8b569ab1f0e23afe26660078c07a23e286aad6744583a3ef`. A cross-root audit found these earlier caches outside the Modal-only tier; negative results and original numeric values are preserved.

Two original containers retain335 members and8,627 path aliases. The native-export context contains a243,960-byte BSD-3-Clause tifffile wheel with its license. No RGB dataset/fixture images, vendor backbone weights, credentials, owner curriculum or unselected partial/upstream references are included. Review covered118,688 array headers and32 string arrays; int64 confusion-count tensors were manually distinguished from RGB. Security scans have declared limits.

Prepared metadata is4,434,158 bytes before bounded cards. Counting earlier approved tiers, the new allowance and128MiB source-checkpoint storage headroom gives54,246,230,615 conservative private bytes, below100GB without an upgrade. The reserve is storage planning, not permission for unrelated publication. Upload the exact list, preserve revisions, independently verify every object/member/alias and run a limited functional restore. No cleanup, paid computation or visibility change is authorized.

## Acceptance checkpoint: 10 December 2026

All four separately approved artifact tiers now pass independent full readback. Immutable revisions are Tier1 `5194a635`, Tier2 `82c6be48`, Tier3 `54eee347` and Tier4 `ffdbfce7`. Full values, original publication-list SHA bindings and receipt hashes are in the [recovery record](docs/RECOVERY_VERIFICATION.md) and its linked summary. Actual Tier3 metadata is 4,736,116 bytes; Tier4 metadata is 4,437,843 bytes, both below their approved limits. Earlier paragraphs preserve planning-time measurements and pending status at their capture time.

Original caches, negative numeric values, members and aliases were retained without method-quality filtering. Canonical datasets/vendor checkpoints were independently retrieved from licensed sources, not reuploaded as an additional publication tier. Exact input TARs use small source recipes. Local-only support evidence and the private curriculum remain outside public Git. No new tier, paid service, visibility change or deletion is authorized by this acceptance record.
