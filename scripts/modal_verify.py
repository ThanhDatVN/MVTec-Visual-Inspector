"""CPU Linux verification in the same pinned image as the Modal pilot."""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal
from modal_pilot import image, mounts

app = modal.App("mvi-modal-verify", image=image)


@app.function(cpu=4, memory=8192, timeout=240, volumes=mounts, max_containers=1,
              min_containers=0, scaledown_window=2, retries=0)
def verify() -> dict:
    import subprocess
    import time

    os.chdir("/workspace")
    start = time.perf_counter()
    test = subprocess.run(["python", "-m", "pytest", "tests/models", "tests/test_feature_cache.py",
                           "tests/test_modal_checkpoint.py",
                           "tests/test_synthetic_defects.py", "tests/test_runner.py",
                           "tests/test_config_and_provenance.py", "-m", "not slow", "-q"],
                          check=False, capture_output=True, text=True, timeout=210)
    return {"status": "completed" if test.returncode == 0 else "failed", "exit_code": test.returncode,
            "seconds": time.perf_counter() - start, "stdout": test.stdout, "stderr": test.stderr}


@app.local_entrypoint()
def main():
    record = verify.remote()
    Path("reports/studies/modal/verification.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(record["stdout"][-8000:])
    if record["exit_code"]:
        raise RuntimeError("Linux verification failed; see verification.json")
