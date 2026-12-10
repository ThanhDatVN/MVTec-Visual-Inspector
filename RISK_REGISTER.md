# Archival risk register

Updated 10 December 2026. Priority reflects impact and missing evidence, not a claim that a failure has occurred. The [recovery record](docs/RECOVERY_VERIFICATION.md) distinguishes completed checks from pending transfers.

| Risk | Priority | Evidence / consequence | Control and unresolved condition |
|---|---|---|---|
| Unique assets have no independent remote restore | High | 97.909 GB unique hashed content is not equivalent to a verified remote archive | Retain local copies; upload only reviewed tiers; read back full hashes and pin revisions |
| Source-only backup mistaken for model recovery | High | Current source and fitted subsets have separate independent receipts; neither is native raw-image inference | Separate source/model/data/inference evidence; retain explicit NOT_RUN coverage limits |
| OneDrive deletion propagates | High | Workspace is synchronized; recycle/history are not an independent backup guarantee | No deletion before exact approval; keep owner archive outside OneDrive; do not follow junctions |
| Dataset/model license conflated with MIT | High | Private predictions/features and vendor weights have separate terms | Preserve source MIT; no pixels/maps/weights in Git; private archive and asset-specific review |
| Frozen worker bytes or numerical lineage changed | High | Historical contracts bind exact source/metadata bytes | Add documentation/adapters; preserve workers, line-ending rules and contracts; verify frozen-binding tests |
| Secrets in history or logs | High | Pattern scans report zero findings but cannot cover every format | Full-ref and final staged scans; placeholder examples; never print tokens; keep credentials outside payloads |
| CPU CI omits optional research tests | Medium | Baseline collection failures and the initial research-path CI failure are preserved | Corrected source passes690 independent Torch CPU tests and11 hosted jobs; native CUDA parity remains NOT_RUN |
| Recovery metadata normalization | High |5fbefce normalized five new JSON recovery files in Git | Corrected2f48f995 has scoped raw-byte attributes, direct Git-blob guards and actual independent pilot restoration; preserve the failed checkpoint |
| HF quota or account loss | High | Authenticated preflights and all approved payloads give a conservative54.247GB total including source headroom | Keep private, no paid upgrade; independently read back exact revisions; retain access/restore metadata |
| Remote private Modal-only model state | High | Read-only recovery covers147 exact fitted/provenance files, not every asset referenced by original indices | Fresh HF bytes and PCA/mining/classic CPU replay pass; vendor/fixture mapping and native backend qualification remain separate |
| Cross-root legacy evidence omitted | High | Modal-only tier did not cover earlier notebook/report runs | A full-manifest gap audit led to separately approved Tier4; its 1,200 objects and all declared container members/aliases now pass independent checks; keep local-only support separate |
| Canonical dataset/vendor hosting is external | High | Complete current licensed-source bytes and member hashes pass; the owner does not control those repositories/hosts | Preserve immutable revision, SHA and license records; future host retention is not guaranteed; owner-private redistribution would require a separately reviewed payload and rights plan |
| Benchmark development overfitting | High | Public originals reused repeatedly; private server feedback already seen | Record feedback history, matched controls and locked future protocols; no claim of untouched private evaluation |
| Ranking gain mistaken for better masks or lower latency | Medium | AU-PRO rises 8.50/9.59; F1 nearly unchanged; new runtime/memory missing | Explain metric targets; report unmeasured fields; require paired mask and end-to-end latency studies |
| Hash duplicates removed without path/provenance review | High | 2.009 GB repeated content; download blocks retained | Hash equality is not deletion permission; restore path maps; no broad deduplication |
| Prior automatic deletion rejection bypassed | High | Block-cache cleanup was rejected; nothing deleted | Preserve the decision; do not retry with alternate tools; require exact owner review and applicable approval checks |
| Owner archive remains on same physical laptop | High | Outside Git/OneDrive protects privacy, not disk failure | Keep original assets; owner may choose an encrypted second-device backup in a later reviewed step |

Actual deletion remains **NOT_AUTHORIZED**. Approved artifact tiers 1–4, AD2 and DINO7B now pass independent byte/member checks, with scoped functional restore receipts. Native raw-image inference and full manifest expansion remain NOT_RUN. Local-only evidence remains on the same physical laptop. Final source documentation publication and an exact owner-reviewed cleanup plan are separate remaining steps.
