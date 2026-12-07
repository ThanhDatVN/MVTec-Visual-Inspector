# Full inference and native submission archive

07 December2026, Asia/Saigon. The user will upload the finished archive manually.

All three frozen private inference components complete4090 originals with exact input hashes, native geometry, finite float32 quarter maps and durable per-image checks. Every GPU child has a successful attempt receipt; source audits pass and all owned GPU apps are stopped.

| Component | Original qualified backend | Images | Result |
|---|---|---:|---|
| DINO/native CNN base and original strong masks | A10, frozen combined loader with native-only arithmetic proxy | 4090 | PASS |
| PCA | A100-80GB, original coefficients and P95 | 4090 | PASS |
| Hard-mining reconstruction | H100, original seed0 weights and normal tails | 4090 | PASS |

[Component completion receipt](studies/modal/full-private-components-summary.json). The classic controller briefly appeared as FAILURE in a call-graph observation while `get(timeout=0)` had no result, and an app log contained SIGTERM. It subsequently returns PASS with all9 calls SUCCESS and the same eight GPU call IDs. The process identity and restart mechanism are unconfirmed. [Transient observation](studies/modal/round51-proxy-private/transient-controller-observation.json) is retained; no manual GPU rerun or extra recovery job was launched.

The [actual public replay](49-actual-native-public-replay.md) remains fixed: native-float16 development macro AU-PRO@0.05 is0.688688427137, compared with current0.639820. All8 categories improve; both extra seeds pass every registered safeguard. The data are reused public development originals, not held-out generalization evidence. Original mask pixels/counts remain unchanged; no private quality score is established.

The CPU owner passes eight native F16 public fixtures bit for bit across Windows/Modal, including compressed TIFF write/readback. Its [timing receipt](studies/modal/round58-native-profile/result.json) supports the registered7200s /0.70 USD export allocation. The sampled TIFF size projects17.3GB before mask/archive overhead, so the final-owner transfer envelope is6 USD; live cumulative usage plus compute/transfer holds and2 USD reserve must remain below30 USD.

Native export is pending. Delivery requires all8180 original-resolution TIFF/PNG outputs, strict finite float16/binary validation, the unchanged official checker, every archive member's SHA readback, a complete local archive download and an independent local member/SHA readback. No archive is declared ready in this interim report.

All569 local CPU tests pass. The metadata collector now lists only shallow receipt directories, avoiding a recursive scan through thousands of prediction/checkpoint files after a streamed listing lost its connection. This changes collection only; model workers and their recorded sources remain unchanged.

Local handoff additionally verifies the render provenance against the frozen input manifest, renderer SHA, public proof, three input archives and every validated TIFF/PNG member hash. The archive, validation and provenance each receive a checksum. Mutation tests reject wrong inputs, masks, paths, renderer identity and duplicate images.

An actual metadata preflight detects a blocking Modal iterator inside the downloader's SDK event loop. The corrected reader uses the async iterator, enforces a byte bound and successfully reads the2,337,955-byte real render receipt. Its input/code/identity checks pass for all4090 images; archive readback remains a separate required gate. A regression test forbids the blocking iterator.

[Execution protocol](../docs/24-research-to-submission.md). [Further mechanism tests](../docs/25-next-mechanism-tests.md).
