# Deployment boundary

The supported package service loads a fitted artifact exported through `inspector export`. An artifact includes the model/bank representation, metadata, preprocessing, frozen threshold and fit provenance. Serving does not derive a fresh threshold from incoming requests.

```powershell
inspector export -c configs/data/visa_pcb1.yaml -c configs/recipes/confirmation-v1-patchcore-640.yaml --data-root data/raw/VisA_20220922 --category pcb1 --out artifacts/pcb1
inspector serve --artifact artifacts/pcb1
```

Export requires actual fitted-data/model dependencies; it is not a no-data smoke command. The FastAPI service exposes `/health` and `/predict`; optional map overlays and nearest-normal explanations are supported by the relevant artifact path. Input guards may refuse images whose exposure/focus is outside the recorded domain. A refusal is not a defect detection and must be reported separately.

The Dockerfile is a CPU service image. It downloads backbone weights during build, mounts the fitted artifact read-only and does not bake dataset images into the image. Review the specific weight license before publishing a built image. A successful source audit does not establish that a Docker image has been built, tested or legally cleared for every distribution channel.

The native7B ungated submission uses separately qualified research backends and cached component packs. It has not been integrated into the package artifact loader or promoted into production. Its server accuracy and warm feature speedups are not the latency/memory figures of the original API. Do not advertise a native7B service or a real-time end-to-end measurement that was never implemented.

Before any integration, pin the runtime and weight revisions, repeat normal/public arithmetic parity, verify native map/mask behavior and measure the complete pipeline on one hardware setup. Keep service/resource changes separate from quality changes. The archival task starts no deployment, endpoint, paid cloud job or benchmark submission.
