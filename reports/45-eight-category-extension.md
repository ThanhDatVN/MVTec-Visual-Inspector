# R49-R54: eight-category extension and submission readiness

Protocol06 December, full-eight result07 December2026, Asia/Saigon. All public evidence is reused development. No private quality result is available.

The six-category paired fit passed all normal/resource gates. This establishes a valid comparison, not an accuracy improvement.

| category | selected std loss | selected mining loss | audit std / mining | peak host GiB | peak GPU GiB |
|---|---:|---:|---:|---:|---:|
| can | 0.1093 | 0.1184 | 0.1037 / 0.1137 | 21.299 | 14.966 |
| fabric | 0.0973 | 0.0985 | 0.0943 / 0.0956 | 39.451 | 17.577 |
| fruit_jelly | 0.0808 | 0.0898 | 0.0803 / 0.0898 | 27.411 | 15.846 |
| rice | 0.0828 | 0.0799 | 0.0830 / 0.0800 | 39.455 | 17.577 |
| vial | 0.0677 | 0.0709 | 0.0671 / 0.0702 | 23.878 | 15.342 |
| walnuts | 0.0951 | 0.0925 | 0.1019 / 0.0971 | 39.455 | 17.577 |

Both heads use 48 fit originals, 8 selection originals and 8 audit originals. Each head receives 500 optimizer updates with identical initialization, image order and dropout per pair. Checkpoint selection uses normal cosine loss; the audit opens only after weights are hashed. All 56 cached target records match fresh profile hashes and strides.

**Full-eight quality gate: FAIL.**

| contrast | macro delta | regular delta | shift delta | worst category delta | pass |
|---|---:|---:|---:|---:|---|
| primary | +0.035373 | +0.029126 | +0.035386 | -0.025865 | False |
| extension_objective | +0.039866 | +0.043095 | +0.039266 | +0.010732 | True |
| supplier_at_tail | +0.033498 | +0.026711 | +0.033735 | -0.026411 | False |

| category | F7 PCA current | mining-tail float16 | delta | mining minus standard |
|---|---:|---:|---:|---:|
| can | 0.247499 | 0.250200 | +0.002701 | +0.051353 |
| fabric | 0.606370 | 0.773641 | +0.167271 | +0.049527 |
| fruit_jelly | 0.517675 | 0.533927 | +0.016252 | +0.010732 |
| rice | 0.724893 | 0.752917 | +0.028024 | +0.061299 |
| sheet_metal | 0.688505 | 0.765393 | +0.076888 | +0.027204 |
| vial | 0.865213 | 0.857019 | -0.008194 | +0.039321 |
| wallplugs | 0.718388 | 0.744293 | +0.025905 | +0.048551 |
| walnuts | 0.750017 | 0.724152 | -0.025865 | +0.026967 |

Maximum native float16/float32 AU-PRO error: 0.00002745. Strong M02 mask pixel/image counts preserved: True.

![Locked category contrasts](figures/round16-eight-category-contrasts.png)

The original reference export failed on a legacy category marker; recovery verifies the original global identity and reproduces every old mask byte from the frozen raw fusion and rule. The failed run and its charges remain recorded. The first direct bridge failed before downloading (HTTP403); the SDK HTTP client transfer passed all file hashes. No account credentials or temporary download URLs are written to reports.

| stage | account | root status | worker active estimate, USD | held / cap, USD |
|---|---:|---|---:|---:|
| round16-public-warm | 4 | completed | 0.020995 | 0.113416 / 0.50 |
| round16-normal-profile | 4 | completed | 1.185833 | 3.264188 / 4.00 |
| round16-reference-export | 1 | failed | 0.021089 | 0.088634 / 0.15 |
| round16-reference-recovery | 1 | completed | 0.077308 | 0.088634 / 0.10 |
| round16-reference-pack | 1 | completed | 0.019463 | 0.028846 / 0.04 |
| round16-paired-fit | 4 | completed | 1.762952 | 3.773220 / 4.50 |
| round16-reference-bridge | 4 | failed | 0.000035 | 0.128284 / 0.15 |
| round16-reference-bridge-recovery | 4 | completed | 0.004124 | 0.128284 / 0.15 |

Worker estimates exclude controllers, startup/build, storage and egress. Cumulative account meters are retained in closeouts; they are not per-stage invoices. All listed apps are stopped with zero visible MVI tasks at closeout.

Research alternatives, fixed gates and export requirements: [research plan](../docs/24-research-to-submission.md). The official checker is downloaded from MVTec and remains unmodified. The local preflight additionally requires 4,090 input identities, 8,180 native outputs, finite float16 maps, binary PNG masks, exact file sets and SHA readback. The user will upload a validated archive; no web submission has been made.

Validation: 524 CPU tests pass (`pytest --ignore=tests/models -q`). Local Torch model collection remains limited by c10.dll; this is not a full Torch-suite pass. The actual H100 profile and paired-fit receipts provide remote numerical/resource evidence.

The original R53 can scoring entry has no completion receipt; 0.081943 USD remains held for the unresolved start. The root failed and was stopped. R54 explicitly recovered CPU scoring without repeating GPU inference; its measured worker estimate is 0.130356 USD against cap 1.00 USD. Fabric and all current-control metrics replay exactly; neither the old failure nor its reservation was erased.

Since the worst-category safeguard failed, round17 seed replication and full private inference remain unlaunched. The next hypothesis retains both suppliers globally: see the R56 complement pre-registration in the research plan.
