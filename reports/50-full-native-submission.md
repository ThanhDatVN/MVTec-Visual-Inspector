# Full native submission ready for manual upload

08 December 2026, Asia/Saigon. Recipe frozen 07 December; the filename retains that freeze date.

**READY.** The complete archive is stored locally and passes the unchanged official checker, cloud and local per-member readback, whole-archive SHA and render-lineage verification. The user will upload it manually; no web submission has occurred.

[Local archive](../artifacts/submissions/mvi-ad2-global-sum10-seed0-20261207/mvi-ad2-global-sum10-seed0-20261207.tar.gz) (ignored by Git), **16,894,090,389 bytes** (16.894 GB).

```text
2525e75b62ff752ff012092acf209e787b8aed1fd6e94b971b199f9f0c6bc53e
```

[Upload notes](../artifacts/submissions/mvi-ad2-global-sum10-seed0-20261207/HUONG-DAN-NOP.txt), [checksums](../artifacts/submissions/mvi-ad2-global-sum10-seed0-20261207/SHA256SUMS.txt), [local readback](../artifacts/submissions/mvi-ad2-global-sum10-seed0-20261207/local-readback.json), [machine-readable final proof](studies/modal/full-native-submission-summary.json).

## What is inside

4,090 original-resolution float16 TIFF maps and 4,090 original strong binary uint8 PNG masks, across all 8 categories and both private splits. All 8,180 archive members are regular files with the required names. There are no input RGB images, labels, weights or provenance files inside the submission archive.

| Component | Qualified backend | Private originals | Result |
|---|---|---:|---|
| DINO/native CNN base and original strong masks | A10, frozen combined loader with native-only arithmetic proxy | 4090 | PASS |
| PCA | Original A100-80GB coefficients, arithmetic and P95 | 4090 | PASS |
| Normal hard-mining reconstruction | Original H100 seed0 weights and normal tails | 4090 | PASS |

One global seed0 sum10 formula is used for every category. All fitted weights, normal statistics, tails and mask rules were frozen before private features. The strong mask branch remains separate from the continuous score. This is a new global composition, with no claim of exact legacy v6/LR2 reproduction or production promotion.

## Validation and quality scope

- Every input identity/hash and native geometry matches the registered 4,090-image inventory. All TIFF values are finite float16; masks are single-channel uint8 in {0,255}.
- The unchanged MVTec checker succeeds. Every archive member matches its validated file SHA on the CPU owner and again after local download; the complete local archive matches the SHA above.
- Render provenance binds all 4,090 inputs and 8,180 outputs to the frozen public proof, three component archives, renderer SHA and exact runtime. Eight public native F16 fixtures are bit equal across Windows/Modal.
- All 569 local CPU tests pass. Model qualification uses actual normal/public Modal replays. No model or threshold was selected from private data.

Actual public development macro AU-PRO@0.05 is **0.688688427137**, versus current 0.639820. All 8 categories improve; both extra seeds pass every registered safeguard, reaching 0.687945 and 0.688030. Original public mask pixels/counts are unchanged. These 1,084 public originals were reused for development; no held-out generalization, private quality, leaderboard rank or F1 gain is claimed.

[Actual native public proof](49-actual-native-public-replay.md), [global family](46-global-composition-family.md), [seed confirmation](47-all-eight-seed-confirmation.md), [deployment parity history](48-deployment-parity.md).

## Budget and closure

| Modal account | Latest cumulative gross meter, USD | Active owned tasks |
|---|---:|---:|
| 1 | 24.393933 | 0 |
| 2 | 21.969602 | 0 |
| 3 | 22.441760 | 0 |
| 4 | 23.082625 | 0 |
| 5 | 17.658392 | 0 |

All five accounts remain below the user's 30 USD limit and all owned apps are stopped. Receipts use Asia/Saigon dates and retain 2 USD/account for delayed billing/storage/overhead. Even retaining the full 6 USD final-transfer hold, account5's latest meter plus hold and reserve is 25.658392 USD. These cumulative meters include earlier research and may lag; they are not per-study invoices. [Budget receipts](studies/modal/account-budget/).

The transient classic-controller FAILURE observation and app SIGTERM log remain [recorded](studies/modal/round51-proxy-private/transient-controller-observation.json). The final root and all eight original GPU calls succeed; process identity/restart cause are unconfirmed, and no manual GPU rerun was launched. Original failed numerical/transport attempts remain in the research history.

The completed archive and source/provenance receipts are preserved. The verified temporary download blocks were removed to reclaim16.89 GB. The user subsequently authorized a separate [follow-up protocol](../docs/26-support-and-native-probes.md). Its candidates are selected using public/normal evidence and cannot change this frozen archive or use private quality for selection. This archive remains the available trial submission while the follow-up runs.
