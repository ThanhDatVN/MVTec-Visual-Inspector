# Archival risk register

Snapshot: 8 December 2026. Priority reflects impact and missing evidence, not a claim that a failure has occurred.

| Risk | Priority | Evidence / consequence | Control and unresolved condition |
|---|---|---|---|
| Unique assets have no independent remote restore | High | 97.909 GB unique hashed content is not equivalent to a verified remote archive | Retain local copies; upload only reviewed tiers; read back full hashes and pin revisions |
| Source-only backup mistaken for model recovery | High | Existing HF bundle contains source `ace6287`, not data, fitted parameters or current predictions | Separate source/model/data/inference restore levels; mark missing assets UNVERIFIED |
| OneDrive deletion propagates | High | Workspace is synchronized; recycle/history are not an independent backup guarantee | No deletion before exact approval; keep owner archive outside OneDrive; do not follow junctions |
| Dataset/model license conflated with MIT | High | Private predictions/features and vendor weights have separate terms | Preserve source MIT; no pixels/maps/weights in Git; private archive and asset-specific review |
| Frozen worker bytes or numerical lineage changed | High | Historical contracts bind exact source/metadata bytes | Add documentation/adapters; preserve workers, line-ending rules and contracts; verify frozen-binding tests |
| Secrets in history or logs | High | Pattern scans report zero findings but cannot cover every format | Full-ref and final staged scans; placeholder examples; never print tokens; keep credentials outside payloads |
| CPU CI omits optional research tests | Medium | Published baseline had nine missing-Modal collection errors | Candidate skips only unavailable optional modules; separate SDK profile passed 598 tests; hosted CI still NOT_RUN |
| New source not remotely published | Medium | Current archival additions are local pending owner review | Keep baseline and candidate revisions distinct; create and verify a local source bundle |
| HF quota or account loss | High | Free policy lists 100 GB; remaining account quota unverified | Start with reviewed 34.015 GB tier; no paid upgrade; keep local unique assets and reauthentication guide |
| Remote private Modal-only model state | High | This audit inventoried local files, not all live volume contents | Do not claim full inference restore; later read-only asset export/inventory requires its own scope and cost review |
| Benchmark development overfitting | High | Public originals reused repeatedly; private server feedback already seen | Record feedback history, matched controls and locked future protocols; no claim of untouched private evaluation |
| Ranking gain mistaken for better masks or lower latency | Medium | AU-PRO rises 8.50/9.59; F1 nearly unchanged; new runtime/memory missing | Explain metric targets; report unmeasured fields; require paired mask and end-to-end latency studies |
| Hash duplicates removed without path/provenance review | High | 2.009 GB repeated content; download blocks retained | Hash equality is not deletion permission; restore path maps; no broad deduplication |
| Prior automatic deletion rejection bypassed | High | Block-cache cleanup was rejected; nothing deleted | Preserve the decision; do not retry with alternate tools; require exact owner review and applicable approval checks |
| Owner archive remains on same physical laptop | High | Outside Git/OneDrive protects privacy, not disk failure | Keep original assets; owner may choose an encrypted second-device backup in a later reviewed step |

Actual deletion remains **NOT_AUTHORIZED**, publication **PENDING_OWNER_REVIEW**, and heavy-asset restoration **UNVERIFIED**.
