"""Read-only fitted-state numerical probe in the original owner's CUDA image/cache."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_full_common import attempt, reserve
from modal_head_common import fingerprint
from modal_round2_common import frozen_baseline_paths
from modal_round14_common import read, sha, source_gate

ROOT = baseline.REPO / "reports/studies/modal"
STUDY = "round39-source-owner-probe"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def probe(p, directory):
    import importlib.metadata

    import numpy as np
    import torch
    from modal_full_protocol import relative_rms
    from modal_original_classic import configured_model

    from inspector.data.transforms import load_image
    from inspector.evaluate import SplitPredictions

    cat = "walnuts"
    source = Path("/results" + p["fitted_pack"])
    reference = Path("/results" + p["reference"])
    view = Path(directory) / "view"
    for rel in ("index.json", cat + "/index.json"):
        target = view / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / "staging/classic" / rel, target)
    for name in ("bank.npz", "meta.json"):
        target = view / cat / "banks/dino" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(reference / cat / "banks/dino" / name, target)
    index_sha = sha(view / "index.json")
    assert index_sha == p["classic_index_sha256"]
    bundle = {"directory": str(view), "index_sha256": index_sha}
    model, index = configured_model(bundle, cat, "dino")
    base, manifest, _, frozen = frozen_baseline_paths(cat, p["controls"])
    original = SplitPredictions.load(frozen / "tiled_knn", "validation", root=base / "data")
    inputs = {r["id"]: r["sha256"] for r in manifest["entries"]}
    checks = []
    for row in index["records"]["validation"][:3]:
        path = base / "data" / row["id"]
        assert sha(path) == inputs[row["id"]]
        actual = model.predict_raw(load_image(path)).raw_map.astype(np.float16)
        expected = original.raw_maps[original.ids.index(row["id"])].astype(np.float16)
        checks.append({"id": row["id"], "raw_float16_bit_equal": np.array_equal(actual, expected),
                       "raw_relative_rms": relative_rms(actual, expected),
                       "maximum_absolute_error": float(np.abs(actual.astype(np.float32) - expected.astype(np.float32)).max()),
                       "unequal_raw_pixels": int(np.count_nonzero(actual != expected))})
    return {"passed": True, "operational_only": True, "original_owner_raw_replay_passed": all(r["raw_float16_bit_equal"] for r in checks),
            "records": checks, "private_rgb_opened": 0, "public_rgb_opened": 0, "new_fit": False,
            "backend": {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "cuda": torch.version.cuda,
                        "cudnn": torch.backends.cudnn.version(), "cublas": importlib.metadata.version("nvidia-cublas-cu12"),
                        "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                        "fp16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction}}


@app.function(gpu="A10", cpu=4, memory=32768, timeout=180, volumes=baseline.mounts,
              env={"HF_HUB_OFFLINE": "1"}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def run(p, directory, hourly):
    source_gate(p)
    reserve(p, directory, [("probe", 180, hourly)])
    baseline.write_json(Path(directory) / "calls.json", {})
    status = {"status": "running", "phase": "owner_probe"}
    try:
        result = attempt(p, directory, "probe", 180, hourly, lambda: probe(p, directory))
        baseline.write_json(Path(directory) / "result.json", result)
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1000])
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "1"
    name = "configs/experiments/modal/round39-source-owner-probe-v1.json"
    cfg = read(baseline.REPO / name)
    parent = read(ROOT / "round22-fitted-pack/launch.json")
    result = read(ROOT / "round22-fitted-pack/result.json")
    p = {"contract": cfg, "fitted_pack": parent["remote_directory"], "reference": parent["payload"]["reference"]["directory"],
         "controls": parent["payload"]["controls"]["walnuts"],
         "classic_index_sha256": next(r["index_sha256"] for r in result["archives"] if r["lane"] == "classic"),
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in ("modal_round39_owner_probe.py", "modal_original_classic.py", "modal_full_common.py",
                     "modal_full_models.py", "modal_full_protocol.py", "modal_round2_common.py", "modal_round14_common.py", "modal_head_common.py", "modal_baseline.py")}}
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + cfg["budget_usd"] + .65 + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    hourly = float(live["gpu_hour_cost_a10g"]) + 4 * float(live["cpu_hour_cost"]) + 32 * float(live["mem_gib_hour_cost"])
    assert 210 * hourly / 3600 <= cfg["budget_usd"] and not (ROOT / STUDY / "launch.json").exists()
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint(p)
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = run.spawn(p, directory, hourly)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "planned_usd": 210 * hourly / 3600,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "retained_egress_usd": .65, "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": 210 * hourly / 3600}))
