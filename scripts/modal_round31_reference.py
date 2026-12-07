"""Export only original raw DINO/native/legacy CNN fixtures; no new inference."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_full_common import attempt, reserve
from modal_head_common import fingerprint, save_npz
from modal_round2_common import frozen_baseline_paths
from modal_round14_common import read, sha, source_gate

ROOT = baseline.REPO / "reports/studies/modal"
STUDY = "round31-component-reference"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def pack(p, directory):
    import numpy as np

    from inspector.evaluate import SplitPredictions

    original = Path("/results" + p["reference_directory"])
    assert sha(original / "reference.json") == p["reference_sha256"]
    ref = read(original / "reference.json")
    rows = []
    folder = Path(directory)
    for cat in p["contract"]["categories"]:
        base, _, _, frozen = frozen_baseline_paths(cat, p["controls"][cat])
        for split in p["contract"]["splits"]:
            models = {"dino": SplitPredictions.load(frozen / "tiled_knn", split, root=base / "data"),
                      "mask_cnn": SplitPredictions.load(frozen / "patchcore", split, root=base / "data"),
                      "native_cnn": SplitPredictions.load(Path("/results" + p["native_directory"]) / cat / "native", split, root=base / "data")}
            records = ref["categories"][cat]["normal" if split == "validation" else "public"][:3]
            for row in records:
                arrays, sizes = {}, {}
                for name, predictions in models.items():
                    i = predictions.ids.index(row["id"])
                    arrays[name] = predictions.raw_maps[i].astype(np.float16)
                    sizes[name] = {"input": list(predictions.input_sizes[i]), "native": list(predictions.native_sizes[i])}
                rel = "maps/" + fingerprint(row["id"])[:24] + ".npz"
                key = fingerprint({"original": row["sha256"], "raw_fixtures": p["identity"]})
                save_npz(folder / rel, arrays, key)
                rows.append({"id": row["id"], "native": row["native"], "sizes": sizes, "path": rel,
                             "key": key, "sha256": sha(folder / rel)})
    baseline.write_json(folder / "fixtures.json", {"records": rows, "private_rgb_opened": 0, "new_gpu_inference": False})
    path = folder / "component-fixtures.tar"
    with tarfile.open(path, "w") as tar:
        tar.add(folder / "fixtures.json", arcname="fixtures.json")
        tar.add(folder / "maps", arcname="maps")
    result = {"passed": True, "archive": {"path": path.name, "bytes": path.stat().st_size, "sha256": sha(path)},
              "fixtures_sha256": sha(folder / "fixtures.json"), "originals": len(rows), "private_rgb_opened": 0}
    baseline.results.commit()
    return result


@app.function(cpu=4, memory=16384, timeout=300, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def run(p, directory, hourly):
    source_gate(p)
    reserve(p, directory, [("pack", 300, hourly)])
    baseline.write_json(Path(directory) / "calls.json", {})
    status = {"status": "running", "phase": "pack"}
    try:
        result = attempt(p, directory, "pack", 300, hourly, lambda: pack(p, directory))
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
    name = "configs/experiments/modal/round31-component-reference-v1.json"
    cfg = read(baseline.REPO / name)
    old = read(ROOT / "round22-fitted-pack/launch.json")["payload"]
    p = {"contract": cfg, "controls": old["controls"], "reference_directory": old["reference"]["directory"],
         "reference_sha256": old["reference"]["sha256"], "native_directory": old["pca"]["directory"],
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in ("modal_round31_reference.py", "modal_full_common.py", "modal_round2_common.py",
                     "modal_round14_common.py", "modal_head_common.py", "modal_baseline.py")}}
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + cfg["budget_usd"] + .65 + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    hourly = 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"])
    assert 330 * hourly / 3600 <= cfg["budget_usd"] and not (ROOT / STUDY / "launch.json").exists()
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint(p)
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = run.spawn(p, directory, hourly)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "planned_usd": 330 * hourly / 3600,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": 330 * hourly / 3600}))
