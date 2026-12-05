"""R50: full-cache native normal profile for the six declared categories."""
from __future__ import annotations

import modal
import modal_baseline as baseline
from modal_round13_cache import profile
from modal_round14_common import attempt
from modal_round16_common import launch, run_pipeline, sha

STUDY = "round16-normal-profile"
app = modal.App("mvi-" + STUDY, image=baseline.image)


@app.function(gpu="H100!", cpu=4, memory=65536, timeout=360, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def worker(cat, p, directory, hourly):
    from pathlib import Path

    def run():
        assert sha(Path("/results" + p["warm"]["directory"]) / "result.json") == p["warm"]["result_sha256"]
        return profile(cat, p, directory)

    return attempt(p, directory, cat + "-profile", 360, hourly, run)


@app.function(cpu=.125, memory=512, timeout=7200, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    return run_pipeline(p, directory, rates, worker, "profile", gpu=True)


@app.local_entrypoint()
def main():
    launch(STUDY, pipeline, gpu=True)
