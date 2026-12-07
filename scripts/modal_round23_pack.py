"""Export frozen HM seed0 parameters and normalized golden arrays, without inference."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_durable_control import DurableControl
from modal_full_common import attempt, reserve
from modal_head_common import fingerprint, save_npz, verified
from modal_round14_common import read, sha, source_gate
from report_round11 import closed

STUDY = "round23-head-pack"
ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def pack(p, directory):
    import numpy as np
    from modal_round16_scoring import array
    from modal_round18_complement import head

    folder = Path(directory) / "staging"
    files, categories = [], {}

    def register(path, rel):
        assert not Path(rel).is_absolute() and ".." not in Path(rel).parts
        assert not any(row["path"] == rel for _, row in files)
        row = {"path": rel, "sha256": sha(path), "bytes": path.stat().st_size}
        files.append((path, row))
        return row

    def generated(rel, data):
        path = folder / rel
        baseline.write_json(path, data)
        return register(path, rel)

    old_root = Path("/results" + p["seed0_assets"]["remote_directory"])
    assert sha(old_root / "reference.json") == p["seed0_assets"]["reference_sha256"]
    old_ref = read(old_root / "reference.json")
    for cat in p["contract"]["categories"]:
        start = len(files)
        if cat in p["known_categories"]:
            fit = old_ref["categories"][cat]["fit_receipt"]
            weights = old_root / "weights" / cat / "weights.npz"
        else:
            root = Path("/results" + p["trained_parent"]["directory"])
            assert sha(root / cat / "fit-receipt.json") == p["trained_parent"]["sha256"][cat]
            fit = read(root / cat / "fit-receipt.json")
            weights = root / cat / "weights.npz"
        assert fit["passed"] and sha(weights) == fit["sha256"] and verified(weights, fit["key"])
        with np.load(weights, allow_pickle=False) as z:
            params = {k.removeprefix("mean_hm/"): z[k].copy() for k in z.files if k.startswith("mean_hm/")}
        assert params and all(np.isfinite(v).all() for v in params.values())
        key = fingerprint({"source": fit["sha256"], "prefix": "mean_hm/", "deployment_seed": 0})
        path = folder / cat / "weights.npz"
        save_npz(path, params, key)
        weight_info = register(path, cat + "/weights.npz")
        register(path.with_suffix(".json"), cat + "/weights.json")
        records = {}
        for split in ("validation", "test_public"):
            root, info, fields = head(cat, split, p)
            if split == "validation":
                normal = info
                field = fields["mean_hm"]
                assert info.get("seed0_weights_sha256", info["weights_sha256"]) == fit["sha256"]
                assert info["passed"] and info["backend"] == fit["backend"]
            rows = []
            for old in info["records"]:
                value = array(root, old, fields["mean_hm"])
                if split == "validation":
                    value = (value / normal["p95"][field]).astype(np.float32)
                rel = cat + "/golden/" + split + "/" + fingerprint(old["id"])[:24] + ".npz"
                path = folder / rel
                map_key = fingerprint({"policy": p["identity"], "source": old["sha256"], "field": fields["mean_hm"], "split": split})
                save_npz(path, {"hm": value}, map_key)
                saved = register(path, rel)
                register(path.with_suffix(".json"), str(Path(rel).with_suffix(".json")))
                rows.append({**{k: old[k] for k in ("id", "native", "label")}, **saved, "key": map_key})
            records[split] = rows
        cal_path = Path("/results" + p["calibration_source"]["directory"]) / cat / "calibration.json"
        assert sha(cal_path) == p["calibration_source"]["sha256"][cat]
        tail = read(cal_path)["tails"]["mean_hm"]
        categories[cat] = generated(cat + "/index.json", {
            "category": cat, "deployment_seed": 0, "source_weights_sha256": fit["sha256"],
            "weights": {**weight_info, "key": key}, "decoder": p["decoder"], "teacher_layers": [9, 17, 25, 33],
            "p95": normal["p95"][field], "tail": tail, "backend": fit["backend"], "records": records,
            "files": [r for _, r in files[start:]]})
        print(cat + ": locked seed0 mining head and golden arrays indexed", flush=True)
    index = generated("index.json", {"lane": "hm", "destination_account": 5, "categories": categories,
                                     "global_files": [], "private_rgb_opened": 0, "new_fit": False})
    path = Path(directory) / "hm.tar"
    with tarfile.open(path, "w") as tar:
        for source, row in files:
            tar.add(source, arcname=row["path"], recursive=False)
    checkpoint = Path(p["prepared"]["checkpoint"])
    assert checkpoint.stat().st_size == p["prepared"]["bytes"] and sha(checkpoint) == p["prepared"]["sha256"]
    result = {"passed": True, "archive": {"lane": "hm", "path": path.name, "sha256": sha(path),
              "bytes": path.stat().st_size, "index_sha256": index["sha256"], "files": len(files)},
              "checkpoint": p["prepared"], "private_rgb_opened": 0, "new_fit": False, "deployment_seed": 0}
    baseline.results.commit()
    return result


@app.function(cpu=4, memory=16384, timeout=1800, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def worker(p, directory, hourly):
    return attempt(p, directory, "pack", 1800, hourly, lambda: pack(p, directory))


@app.function(cpu=.125, memory=512, timeout=5400, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    baseline.results.reload()
    slots = [("controller", 5400, rates["controller"]), ("pack", 1800, rates["cpu"])]
    control = DurableControl(directory, policy=p["identity"], seconds=5400,
                             reserve=lambda: reserve(p, directory, slots), commit=baseline.results.commit,
                             verify=lambda: source_gate(p))
    status = {"status": "running", "phase": "pack"}
    try:
        rows = control.run(["pack"], key=str, spawn=lambda _: worker.spawn(p, directory, rates["cpu"]).object_id,
                           get=lambda call, remaining: modal.FunctionCall.from_id(call).get(timeout=remaining), worker_seconds=1800, width=1)
        baseline.results.reload()
        assert rows["pack"]["passed"]
        baseline.write_json(Path(directory) / "result.json", rows["pack"])
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1600])
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "4"
    _, p = closed("round21-composition-family")
    confirm, _ = closed("round19-confirm-screen")
    assert confirm["receipt"]["root_call"]["status"] in ("completed", "failed")
    cfg = read(baseline.REPO / "configs/experiments/modal/round23-head-pack-v1.json")
    transfer = read(ROOT / "round14-assets/transfer.json")
    p.update(contract=cfg, seed0_assets={k: transfer[k] for k in ("remote_directory", "reference_sha256")},
             calibration_source={"directory": read(ROOT / "round21-composition-family/launch.json")["remote_directory"],
                                 "sha256": {c: sha(ROOT / "round21-composition-family" / c / "calibration.json") for c in cfg["categories"]}})
    for name in ("modal_round23_pack.py", "modal_durable_control.py", "modal_full_common.py"):
        p["sources"][name] = sha(baseline.REPO / "scripts" / name)
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    # Hold the as-yet-unlaunched known-category completion as well as source egress.
    assert gross + cfg["budget_usd"] + cfg["egress_cap_usd"] + .5 + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    rates = {"cpu": 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (1830 * rates["cpu"] + 5430 * rates["controller"]) / 3600
    assert planned <= cfg["budget_usd"] and not (ROOT / STUDY / "launch.json").exists()
    name = "configs/experiments/modal/round23-head-pack-v1.json"
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint({k: v for k, v in p.items() if k != "identity"})
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "future_known_seeds_usd": .5,
                                         "egress_cap_usd": cfg["egress_cap_usd"], "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned}))
