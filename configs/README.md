# Configuration guide

[Project overview](../README.md) · [Architecture](../docs/architecture.md)

A run is described by data, preprocessing, model, post-processing, thresholds and execution
settings. YAML files inherit from other YAML files through `_base_`. Paths in `_base_` are
resolved relative to the file that contains them.

| Path | Purpose |
|---|---|
| [`base.yaml`](base.yaml) | Shared defaults: transforms, validation calibration, metrics, seeds and execution |
| `data/*.yaml` | Dataset layout, category and any dataset-specific preprocessing |
| `models/*.yaml` | Model parameters; files also inherit shared defaults |
| `recipes/*.yaml` | Named experiment recipes, often inheriting a model configuration |

## Merge order

1. Resolve each file's `_base_` chain.
2. Merge repeated `-c` files from left to right; later values win.
3. Apply `--set section.key=value` overrides.
4. Apply dedicated command arguments such as `--data-root` and run-specific categories/seeds.

Mappings merge recursively. Lists are replaced as a whole. Cyclic inheritance and malformed
overrides raise errors. The implementation is [`config.py`](../src/inspector/config.py).

## Start with procedural data

```bash
inspector fixtures --out data/synthetic
inspector run -c configs/data/synth_strip.yaml --data-root data/synthetic --methods mean_intensity --seeds 0 --registry artifacts/smoke/runs
```

The `mean_intensity`, `histogram`, `pixel_pca` and `random` floors need no torch.
Use `--dry-run` to inspect a run plan before fitting.

## Compose a PatchCore run

```bash
inspector run -c configs/data/visa_pcb1.yaml -c configs/recipes/confirmation-v1-patchcore-640.yaml --data-root data/raw/VisA_20220922 --categories pcb1 --seeds 0 1 2 --registry artifacts/reproduction/runs --dry-run
```

Remove `--dry-run` to execute. The [confirmation recipe](recipes/confirmation-v1-patchcore-640.yaml)
fixes the 640 px WRN50 PatchCore configuration and 10k memory bank.
The [reproduction instructions](../reports/00-final-report.md#9-reproducing-the-results)
explain the later component exports and v6 head assembly.

For a development override, append e.g. `--set preprocess.long_side=320`. Changing any
experimental setting creates a different run specification; do not label it as the frozen
confirmation recipe.

## Local paths and results

Supply dataset paths with `--data-root` or `INSPECTOR_DATA_ROOT`; keep machine-specific absolute
paths out of shared configs. Write new registries and derived outputs below `artifacts/`.
Historical evidence remains under `reports/` with the configuration and implementation identity
recorded when each run was made.
