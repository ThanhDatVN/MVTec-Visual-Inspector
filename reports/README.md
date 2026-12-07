# Reports

**Start with [00-final-report.md](00-final-report.md).** It covers the whole project: the final system,
the results, the technical analysis, and the figures. The reports below hold the details of each
experiment, in the order they were run. Every number in them traces back to a run in `runs/` or to
a table in `studies/`.

## Experiment register

| id | question | data | result | report |
|---|---|---|---|---|
| P2 | Is the evaluation code correct? (Gate G2) | synthetic fixtures | Random, perfect and inverted controls hit their analytic values; the 1% false-alarm target is unattainable with small calibration sets | [P2](01-evaluation-apparatus.md) |
| P3 | First numbers on real data | VisA, 3 development categories | Superseded by E00–E04 (protocol v1 defects F01–F04); split audit and licence resolution still stand | [P3](02-first-visa-runs-protocol-v1.md) |
| A4 | Are there near-duplicates across splits? (leakage rule L6) | VisA, all 12; AD 2; MPDD | No train/test leak: test images are no closer to training than training images are to each other | [A4](03-near-duplicate-audit.md) |
| E00–E04 | Which model, resolution and bank? | VisA, 3 development categories | Resolution is the largest effect (320 → 640 px: +0.03 to +0.25 AUROC); a fixed 10k bank costs nothing | [E00–E04](04-visa-development.md) |
| E08 | How robust is the frozen recipe to optical change? | VisA development | The ranking outlives the operating point; input guards refuse every breaking corruption | [E08](05-robustness.md) |
| E09 | How many normal images are needed? | VisA development | 10 images at 640 px match the full set at 320 px on two categories | [E09](06-data-efficiency.md) |
| K1 | Sweep, autoencoder, anomalib comparison | VisA development (Kaggle, 126 runs) | Resolution keeps paying past 640 px; `layer2` alone beats `layer2+3`; CAE closed; anomalib not distinguishable | [K1](07-kaggle-studies.md) |
| E8 | Does the screen replicate over 3 seeds? (Gate E) | VisA development | `layer2` at 960 px: `macaroni2` 0.887 → 0.979; candidate v2 | [E8](08-gate-e-followup.md) |
| **E12** | **Confirmation of the frozen v1 recipe** (ADR-11) | VisA, 9 held-out categories | **AUROC 0.981**; H2 confirmed 9/9, H1 not confirmed (4/9) | [E12](09-visa-confirmation.md) |
| **H1** | Transfer to another factory (ADR-12) | MPDD, 6 categories | **AUROC 0.943**, ≥ 0.88 on every category | [H1](10-mpdd-transfer.md) |
| **E13** | Candidate v2 against v1 (ADR-13) | MVTec AD 2 `test_public` | **Not confirmed**; both collapse (AUROC 0.685, 160 false alarms against 29 expected) | [E13](11-ad2-confirmation.md) |
| E14–E20 | Why AD 2 breaks the recipe; lighting remedies; adaptation; resolution | AD 2 `test_public` | Shift captures cause the false alarms; 5 remedies negative; resolution helps but v3 fails its gate on `vial` | [E14–E20](12-ad2-lighting-and-resolution.md) |
| **S1** | v1 on MVTec's server | AD 2 private splits | AU-PRO 37.64 / 35.11, SegF1 26.42 / 23.01 | [E14–E20 §S1](12-ad2-lighting-and-resolution.md) |
| E21–E23 | Localization rebuilt: tiled DINOv3, fusion, masks, learned head | AD 2 `test_public` | v5 then v6: AU-PRO 0.351 → 0.587, SegF1 0.205 → 0.609 (development) | [E21](13-ad2-localization-and-server.md) |
| **S2** | **v6 on MVTec's server** (ADR-17) | AD 2 private splits | **AU-PRO 62.97 / 60.73, SegF1 53.76 / 51.67, ClassF1 79.28 / 79.45**; H5 met | [E21 §12](13-ad2-localization-and-server.md), [final report §5.5](00-final-report.md#55-the-servers-verdict-s2) |
| M00–M01 | Reproducibility repairs, cloud hardware and tile batch pilot | AD 2 development; fixed 72-image subset for hardware | Five GPU runs; provisional A10 batch 2; 112 Linux tests passed. Accuracy gains are not established | [Modal pilot](15-modal-pilot.md) |
| M02a | Full-bank component reproduction on A10 | Already-used AD 2 development; full public splits, seed 0 | All eight evaluated, seven passed; rice AU-PRO drift −0.003054 remains failed. Operative provenance, exact A10 fit-repeat and final wallplugs control passed | [Full-bank baseline](16-modal-full-bank-baseline.md) |
| M03a–M04a | Spatial CNN heads versus a matched LR2 control | AD 2 fruit_jelly, self-excluding synthetic features, seed 0 | CNN5/CNN2 improve AU-PRO but fail standalone mask F1 safeguards. Post-pilot v6 composition: CNN5 AU-PRO 0.5725 versus LR2 0.5218/max-rule 0.5574, identical masks; old mask rule rejects 20/20 normals. No promotion | [Matched head pilot](17-modal-matched-head-pilot.md) |
| R1/R2 | Released SuperADD masks and compressed INP residual heads | AD 2 development; published masks on four categories, residual pilots on fruit_jelly/vial | Matched mask SegF1 0.6149 → 0.6356, ClassF1 0.8419 → 0.8787, map files byte identical; walnuts SegF1 falls, vial rejects all normals. Compressed residual pilots remain below controls after eight exact frozen-head replays. No promotion | [Reference and residual pilot](18-modal-reference-and-residual-pilot.md) |
| R1d | Does the unchanged mask gain extend to all eight categories? | AD 2 development; four additional banks, one fixed procedure, 10k object-paired bootstrap | **Failed:** SegF1 0.6094 → 0.6073, ClassF1 0.8052 → 0.7770; 95% SegF1 delta interval [−0.0306, +0.0202]. wallplugs −0.0933. No global replacement | [Eight-category screen](19-eight-category-mask-screen.md) |
| R3 | Does native CNN input help with matched normals and bank size? | AD 2 development; sheet_metal/wallplugs, 64 normals, 10k layer2 banks, seed 0 | **Failed:** AU-PRO 0.5399 → 0.6207, but SegF1 0.5587 → 0.5134 and ClassF1 0.8205 → 0.8162. wallplugs shift masks regress. No promotion | [Native CNN pilot](20-native-cnn-pilot.md) |
| R4 design | Which mask failure should the next experiment target? | Existing audited public masks plus label-aware GT replay | Remote FP regions dominate wallplugs; can perfect-GT-score replay loses most positives under erosion. Tested morphology prototype and retrieval-residual decoder design; no new model score | [Mask failure research](21-mask-failure-research.md) |
| R4a / smoke | Does component preservation improve masks, and is the vector decoder feasible? | Full eight-category mask screen; six train-normal images for A10 smoke | Mask screen failed: SegF1 0.609422 → 0.609411, ClassF1/maps identical, 2,168 PNGs audited. Vector head 580,097 parameters, 2.425 GiB, NN RMS 0; zero optimizer steps | [Mask execution](22-mask-improvement-experiments.md) |
| R4b | Does a trained full-dimensional residual head meet normal/synthetic calibration? | can/sheet_metal/wallplugs; six heads × 1,000 steps; 48/32/16 disjoint normal roles | No category passed both heads: can scalar only, wallplugs vector only, sheet_metal neither. Zero head public inference; completed workflow, failed candidate | [Trained residual pilot](23-trained-vector-residual-pilot.md) |
| Target | Which current public scores define top 100? | MVTec general leaderboard snapshot, 1,093 result entries | Private SegF1 54.87; private AU-PRO 77.25. v6 reference means 53.76 / 62.97. Matching score ranks do not confirm user entry ownership | [Leaderboard targets](24-mvtec-leaderboard-targets.md) |
| R5 | Does fixed EV=0.99 PCA improve matched KNN maps? | Three-category H+ bank-based adaptation; maps only | Matched pilot passed: macro AU-PRO 0.0949 → 0.2906; below stronger M02 fused context 0.4109. No v6 improvement established | [Subspace map pilot](25-subspace-map-pilot.md) |
| R6 | Does fixed PCA/native-CNN fusion improve the replayed native CNN+DINO control? | CPU-only cached composition on sheet_metal/wallplugs | Failed: macro AU-PRO 0.6207 → 0.4693; shift 0.6162 → 0.4564. Both controls replay exactly. No training or new masks | [PCA and native CNN](26-pca-native-cnn-fusion.md) |
| R30/R31 | Does original-space shared-reference 7B NN improve the exact H100 PCA anchor? | Two reused AD2 development categories; normal proxy then264 public images | Projection stops before public; raw NN macro0.527664 versus PCA0.658340, both categories regress. All apps closed; no fusion/promotion | [Fixed-reference NN](36-fixed-reference-nn.md) |
| R32/R33 | Does native multi-layer contextual reconstruction beat a paired pointwise decoder? | Two reused AD2 development categories;48/8/8 original roles,500 steps/head,264 public images | Attention0.687970 versus pointwise0.718850; both regress on wallplugs versus PCA. Metal improves substantially. Safeguards fail; no fusion/promotion | [Context reconstruction](37-context-reconstruction.md) |
| R34/R35 | Which matched change explains the decoder gains, and can fixed PCA averaging preserve both categories? | Same two reused AD2 development categories; matched48-original PCA controls and frozen map diagnostics | Group PCA improves metal but regresses on wall shift (FAIL); fixed mean50/50 passes both registered component gates, macro0.658340→0.704190. Full-F7 utility tested separately | [Matched layer controls](38-matched-layer-controls.md) |
| R36 | Does the fixed mean component improve actual F7? | CPU-only exact B transfer and historical F7 replay before one locked supplier replacement | F7 macro0.703441→0.708198, below required+0.01 (FAIL); metal improves, wall regresses. All six historical metrics replay exactly; posthoc boost diagnosis separate | [Balanced F7](39-balanced-fusion.md) |
| R37/R38 | Do amplitude alignment and a normal residual distribution improve a frozen cosine-trained decoder? | Same48 fit normals and264 reused public images; identical R33 weights/backend | Aligned L2 macro0.606645, residual distribution0.547905 versus cosine0.718850; all quality gates FAIL after exact replay. Conditional F7 R38 stays unlaunched | [Residual distribution](40-residual-distribution-scoring.md) |
| R39 | Does robust image-wise residual centering remove common nuisance without losing local defects? | Same frozen weights/normal variance, one fixed8×8 block estimator | Stable recovery macro0.547905→0.553148, below required+0.01 and cosine0.718850 (FAIL). Original CUDA failure preserved; all apps closed | [Robust image location](41-robust-image-location.md) |
| R40–R42 | Can matched group routing and normal hard-mining improve reconstruction with full normal caching? | Same two reused categories, four paired6.84M heads,500 steps/head,264 public images | Mining alone macro0.718850→0.756727; combination0.757110 fails added benefit≥0.003 over mining. Full cache/control parity0; all apps closed, no conditional F7/promotion | [Routing and gradient factorial](42-routing-gradient-factorial.md) |
| R44–R47 | Does mining-only gain persist across new seeds and transfer into actual F7? | Fixed normal roles, paired seeds1/2 plus exact seed0 replay on account4; fixed seed0 supplier in account3 F7 | New-seed mean0.717473→0.753323, all5 safeguards PASS. Actual-F70.703441→0.679772 FAIL; normal-shift pixel FPR rises. All apps closed; no promotion | [Mining seed replication and F7](43-hard-mining-seed-replication.md) |
| R48 | Can normal-tail mapping recover mining utility inside F7? | CPU-only PCA/mining × current/tail, identical validation normals and264 reused public originals | All3 gates PASS: F7 macro0.703441→0.754847; mining-tail also exceeds PCA-tail. Twelve control metrics replay exactly, worker estimate0.047745 USD, app stopped; no mask/private promotion | [Normal-tail calibration](44-normal-tail-calibration.md) |

| R49-R53 | Does mining-tail generalize to all8 development categories? | Six paired normal-only fits, fixed full-eight map/mask/float16 contrasts | Full-eight macro0.639820 to0.675193; quality FAIL because walnuts loses0.025865. Mining wins all6 paired comparisons; masks replay. No full private run | [Extension and readiness](45-eight-category-extension.md) |
| Global composition | Can one global supplier combination retain both PCA and mining evidence? | Finite2×2 sum/max and mining cap3/10 family on all1,084 reused public originals | All3 new candidates pass; declared selection chooses sum10, native float16 macro0.688688 versus current0.639820. All8 improve; masks unchanged. Seed confirmation and actual native replay now pass | [Composition family](46-global-composition-family.md) |
| All-eight seed confirmation | Does the frozen global sum10 persist in both additional paired seeds? | Cached and new seed1/2 heads, all8 reused development categories plus separate six-extension gates | Both seeds pass all5 contrasts on both scopes; selected macro0.687945/0.688030. Mining and fusion improve8/8 in both seeds. Deployment0; restored-model shadow checks still required | [Full seed confirmation](47-all-eight-seed-confirmation.md) |
| Deployment portability | Which restored arithmetic is faithful to the frozen artifacts? | Original-backend normal and public replays; preserve failed paths | H100 PCA and separated classic processes rejected. Original A100 PCA/H100 mining pass; combined A10 proxy passes normal qualification and exact public masks | [Deployment parity](48-deployment-parity.md) |
| Actual native replay | Does the actual restored implementation retain the selected native F16 result? | All1084 public originals, canonical/actual F32/F16 and exact mask counts | PASS: macro0.688688427; canonical error0, actual maximum difference7.10e-8; all4 utility gates and quantization bounds pass | [Actual public proof](49-actual-native-public-replay.md) |
| Full native private export | Is the complete user-upload archive structurally and numerically valid? | Frozen4090-image inference; original masks; official checker and cloud/local SHA readback | PASS: all8180 native files and render provenance verified; no private quality score or web submission | [Ready archive and receipts](50-full-native-submission.md) |
| R61 support gates | Does weak-base support block useful PCA/mining evidence? | Two preregistered gates;1084 reused public originals; exact incumbent replay | Both pass seed0 gates; ungated selected, macro0.688688→0.701666. Masks unchanged; paired seed confirmation required | [Support gates](51-support-gate-comparison.md) |
| R60 native mechanism | Which next hypotheses survive direct normal/synthetic probes on native7B? | Eight normal originals,213 forwards, eight layers, procedural heldout/random controls | Repeat exact; nuisance projection and directed layers open matched ablations. ROI2x screen fails. No anomaly quality or private eligibility | [Mechanism probe](52-native-mechanism-probe.md) |
| R63 ungated seeds | Does the fixed ungated winner retain its gain in both additional seeds? | Cached seed1/2; all1084 originals and six-extension scope; no GPU | PASS all contrasts; macros0.700742/0.700743, gains0.012796/0.012713. Seed0 qualified for separate trial export | [Ungated confirmation](53-ungated-seed-confirmation.md) |
| R62/R65 normal mechanisms | Are nuisance-projected covariance and directed ridge numerically feasible? | Same train64/fit48 and six normal-only probe originals | Corrected variance-definition mismatch;179 forwards pass. F32 score RMS≤4.88e-7. Debias changes EV ranks; directed synthetic response weaker than self. No public quality measured | [Normal profile](54-normal-mechanism-profile.md) |
| R66/R68/R71 native family and R73 additive condition | Do capacity-matched debias/locality/direction scorers improve actual ungated utility? | Eight fixed scorers,264 reused public originals; exact replay/legacy checks and nativeF32/F16 | No eligible pilot. Directed utility macro gains0.005016 but wall loses0.012999, failing safeguard. Same-rank debias has little effect; local stays below global. R73 stays unscored because no component qualifies | [Matched native results](56-matched-native-family.md) |

Bold rows are pre-registered tests on held-out data. Everything else is development evidence,
labelled as such where it is reported.

## Other documents

- [14-negative-results.md](14-negative-results.md): 41 ideas that did not work, with what was tried and
  the decision.
- [case-book/](case-book/README.md): individual images that explain a failure mechanism. The
  panels contain dataset pixels, so only the text is committed; `scripts/visa_case_book.py` re-renders
  them locally.
- [figures/](figures/): the figures of the final report (`fig1`–`fig8`, metrics only) and the
  accuracy–cost Pareto table.
- [eda/](eda/), [eda_visa/](eda_visa/): dataset audits and exploratory statistics.
- [archive/](archive/README.md): protocol-v1 results kept as historical evidence. They are not
  headline numbers.

## Data layout

| path | content |
|---|---|
| `runs/<run id>/` | One directory per run: fully resolved spec, result, provenance (git SHA, implementation id, config hash) |
| `results_registry.csv` | All runs in one table, regenerated by `inspector results` |
| `studies/<study>/` | Tables written by the study scripts (`scripts/README.md`) |
| `studies/ad2-server/` | Server results (`server_means.csv`), published references, the proxies |
| `studies/s1-submission/` | The two submissions: recipe, per-category thresholds, archive SHA-256, checker result |

Datasets: VisA © Amazon (CC BY 4.0); MPDD and MVTec AD 2 (CC BY-NC-SA 4.0). No dataset image,
anomaly map or mask is committed; see [ATTRIBUTION.md](../ATTRIBUTION.md).
