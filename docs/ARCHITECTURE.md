# System architecture

The project learns what normal industrial parts look like and scores departures from that appearance. An image-level decision says whether an image needs inspection; a spatial map says where the evidence lies. The two should not be confused with a binary segmentation mask.

There are two implementation tracks. The `inspector` package implements the original, portable model/evaluation/service system. The native7B research track lives in frozen scripts and Modal contracts and produced the latest scored submission. The latter has not been promoted into the packaged API.

```mermaid
flowchart TD
  I[Input image and original identity] --> D[Dataset index and geometry]
  N[Training and validation normals] --> F[Fit models and normal statistics]
  F --> R[Frozen parameters and provenance]
  D --> B[DINO and native CNN retrieval]
  D --> P[Native7B PCA residual]
  D --> H[Normal hard-mining reconstruction]
  R --> B
  R --> P
  R --> H
  B --> U[Global ungated additive map]
  P --> U
  H --> U
  U --> T[Native float16 TIFF maps]
  B --> M[Separately frozen strong mask branch]
  M --> G[Binary uint8 PNG masks]
  T --> A[AU-PRO evaluation]
  G --> C[SegF1 and ClassF1 evaluation]
```

| Responsibility | Implementation | Important invariant |
|---|---|---|
| Configuration | `src/inspector/config.py` | Effective overrides are resolved before identity |
| Dataset roles | `src/inspector/data/` | Training, validation and test identities remain distinct |
| Fit and score | `models/base.py`, `patchcore.py`, `tiled_knn.py` | Fit provenance and native output geometry |
| Evaluation | `evaluate.py`, `metrics/` | Normal pixels are part of the false-positive population |
| Calibration | `postproc/thresholds.py` | Threshold provenance and strict comparison are explicit |
| Experiment identity | `runner.py` | Resolved specification plus result-producing source |
| Deployment | `api/artifact.py`, `api/service.py` | Load a fitted artifact; never recalibrate on requests |
| Native research/export | `scripts/modal_*`, `server_ungated_recipe.py` | Payload hashes, matched replays and archive lineage |

The input array is normally indexed as `(height, width, channels)`, whereas geometry tuples in `RawPrediction` are `(width, height)`. `postprocess_map` reconstructs input geometry, applies smoothing in input-pixel units and restores native geometry. Changing this order changes the evaluated method.

Use the [data pipeline](DATA_PIPELINE.md) to follow one image, the [model design](MODEL_DESIGN.md) to understand the suppliers, and [deployment](DEPLOYMENT.md) for the supported service boundary.
