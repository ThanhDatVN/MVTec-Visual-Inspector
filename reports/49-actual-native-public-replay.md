# Actual native public replay before full submission

07 December 2026, Asia/Saigon. Reused development data; no private quality result.

**PASS.** Actual native-float16 macro AU-PRO@0.05 is 0.688688427137. Canonical selected metrics replay exactly; original mask pixel/image counts match in every category and regular/shift scope.

| category | canonical native F16 | actual native F16 | maximum category/subset difference |
|---|---:|---:|---:|
| can | 0.280313259 | 0.280313259 | 0.00e+00 |
| fabric | 0.781586890 | 0.781586961 | 7.10e-08 |
| fruit_jelly | 0.536230916 | 0.536230916 | 0.00e+00 |
| rice | 0.754546905 | 0.754546905 | 0.00e+00 |
| sheet_metal | 0.764656842 | 0.764656842 | 0.00e+00 |
| vial | 0.866184201 | 0.866184201 | 0.00e+00 |
| wallplugs | 0.764980124 | 0.764980124 | 0.00e+00 |
| walnuts | 0.761008210 | 0.761008210 | 0.00e+00 |

Maximum actual/canonical metric difference is 7.10e-08, versus the registered 0.003 limit. Maximum F16/F32 quantization metric difference is 0.00004674. All four historical utility contrasts pass. The global sum10 operation, seed0, normal P95/tail statistics and strong mask policy remain fixed.

PCA and mining maps reproduce every public original exactly. Combined classic maps are exact except for a tiny fabric drift (maximum RMS9.61e-6, native F16 one ULP); all1084 strong masks are pixel equal to the immutable reference. The actual combined result above includes that drift. The rejected separated-process sheet-metal regression and H100 PCA regression remain preserved.

The source4 cache is an exact SHA-verified mirror of the original bundle. Full classic allocation is USD6.08, with original model arithmetic and four independent A10 categories allowed concurrently under the same sum-of-slots cap. Account4 independently passed all24 normal and24 public portability fixtures before launch. Mining full4090 is complete and SHA-indexed; PCA and classic full inference are running. Final8180-file native export, the unchanged official checker, archive readback and local download/readback remain required. No archive is declared ready here.

[Machine-readable quality proof](studies/modal/full-deployment-public-quality.json). [Deployment parity history](48-deployment-parity.md). [Execution plan](../docs/24-research-to-submission.md).
