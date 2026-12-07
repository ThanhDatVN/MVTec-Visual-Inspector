"""Owner-only fitted artifact bundles; no refit, new inference or private images."""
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
from modal_head_common import fingerprint, save_npz, verified
from modal_round2_common import frozen_baseline_paths
from modal_round4_common import attempt, reserve_slots, source_gate
from modal_round14_common import read, sha
from report_round11 import closed

STUDY = "round22-fitted-pack"
ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def pack(p, directory):
    import numpy as np
    from ad2_e21_fusion import p95
    from modal_round16_scoring import array

    from inspector.evaluate import SplitPredictions

    original = Path("/results" + p["reference"]["directory"])
    assert sha(original / "reference.json") == p["reference"]["sha256"]
    ref = read(original / "reference.json")
    plans = {lane: [] for lane in p["contract"]["lanes"]}
    category_indexes = {lane: {} for lane in plans}
    folder = Path(directory)

    def register(lane, path, rel, expected=None):
        digest = sha(path)
        assert expected is None or digest == expected
        assert not Path(rel).is_absolute() and ".." not in Path(rel).parts
        row = {"path": rel, "sha256": digest, "bytes": path.stat().st_size}
        assert all(r["path"] != rel for _, r in plans[lane])
        plans[lane].append((path, row))
        return row

    def generated(lane, rel, data):
        path = folder / "staging" / lane / rel
        baseline.write_json(path, data)
        return register(lane, path, rel)

    for rel, digest in p["checkpoints"].items():
        register("classic", Path("/cache") / rel, "cache/" + rel, digest)
        if "/snapshots/" in rel:
            repo, revision_file = rel.split("/snapshots/", 1)
            revision = revision_file.split("/", 1)[0]
            path = folder / "staging/classic/cache" / repo / "refs/main"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(revision, encoding="utf-8")
            register("classic", path, "cache/" + repo + "/refs/main")
    for cat in p["contract"]["categories"]:
        begin = {lane: len(plan) for lane, plan in plans.items()}
        source = ref["categories"][cat]
        for name in ("bank.npz", "meta.json"):
            register("classic", original / cat / "banks/dino" / name, cat + "/banks/dino/" + name)
        assert sha(original / cat / "banks/dino/bank.npz") == source["dino_meta"]["bank_sha256"]
        for name in ("bank.npz", "bank.json", "bank-metadata.json"):
            register("classic", original / cat / "banks/native_cnn" / name, cat + "/banks/native_cnn/" + name)
        assert sha(original / cat / "banks/native_cnn/bank.npz") == source["cnn_meta"]["bank_sha256"]
        mask_root = Path("/results" + p["mask_banks"]["directories"][cat]) / cat
        assert sha(mask_root / "replay.json") == p["mask_banks"]["replay_sha256"][cat]
        assert read(mask_root / "replay.json")["passed"]
        mask_meta = read(mask_root / "bank-metadata.json")
        assert sha(mask_root / "bank.npz") == mask_meta["sha256"] and verified(mask_root / "bank.npz", mask_meta["key"])
        for name in ("bank.npz", "bank.json", "bank-metadata.json", "replay.json"):
            register("classic", mask_root / name, cat + "/banks/mask_cnn/" + name)
        pca_root = Path("/results" + p["pca"]["directory"]) / cat
        for name, digest in p["pca"]["metadata_sha256"][cat].items():
            assert sha(pca_root / name) == digest
        fit, norm = read(pca_root / "fit.json"), read(pca_root / "normal.json")
        assert norm["passed"] and sha(pca_root / "pca.npz") == fit["sha256"] and verified(pca_root / "pca.npz", fit["key"])
        for name in ("pca.npz", "pca.json", "fit.json", "normal.json"):
            register("pca", pca_root / name, cat + "/banks/pca/" + name)
        base, manifest, _, frozen = frozen_baseline_paths(cat, p["controls"][cat])
        sigma = {m: manifest["reference"][m]["spec"]["evaluation"]["smoothing_sigma"] for m in ("tiled_knn", "patchcore")}
        legacy = SplitPredictions.load(frozen / "patchcore", "validation", root=base / "data")
        legacy_p95 = p95(legacy, sigma["patchcore"])
        records = {lane: {"validation": [], "test_public": []} for lane in plans}
        for split, old_rows in (("validation", source["normal"]), ("test_public", source["public"])):
            for row in old_rows:
                for lane, field in (("classic", "base"), ("pca", "pca")):
                    rel = cat + "/golden/" + split + "/" + fingerprint(row["id"])[:24] + ".npz"
                    path = folder / "staging" / lane / rel
                    value = array(original, row, field)
                    assert value.dtype == np.float32
                    key = fingerprint({"policy": p["identity"], "source": row["sha256"], "field": field})
                    save_npz(path, {field: value}, key)
                    saved = register(lane, path, rel)
                    register(lane, path.with_suffix(".json"), str(Path(rel).with_suffix(".json")))
                    entry = {k: row[k] for k in ("id", "native", "label")}
                    entry.update(saved, key=key, mask=None)
                    if lane == "classic" and split == "test_public":
                        binary = row["binary"]
                        destination = cat + "/golden_masks/" + fingerprint(row["id"])[:24] + ".png"
                        entry["binary"] = register(lane, original / binary["path"], destination, binary["sha256"])
                    records[lane][split].append(entry)
        category = {"category": cat, "records": records["classic"], "dino_p95": source["dino_p95"],
                    "native_cnn_p95": source["cnn_p95"], "legacy_cnn_p95": legacy_p95, "smoothing_sigma": sigma,
                    "mask_policy": source["mask_calibration"], "mask_metrics": source["mask_metrics"],
                    "files": [r for _, r in plans["classic"][begin["classic"]:]]}
        row = generated("classic", cat + "/index.json", category)
        category_indexes["classic"][cat] = row
        row = generated("pca", cat + "/index.json", {"category": cat, "records": records["pca"],
                        "normalization": {k: norm[k] for k in ("layer_p95", "aggregate_p95")},
                        "files": [r for _, r in plans["pca"][begin["pca"]:]]})
        category_indexes["pca"][cat] = row
        print(cat + ": fitted banks and golden public arrays indexed", flush=True)
    archives = []
    for lane, target in p["contract"]["lanes"].items():
        globals_ = [r for _, r in plans[lane] if r["path"].startswith("cache/")]
        index = generated(lane, "index.json", {"lane": lane, "destination_account": target, "categories": category_indexes[lane],
                          "global_files": globals_, "private_rgb_opened": 0, "new_fit": False})
        path = folder / (lane + ".tar")
        with tarfile.open(path, "w", dereference=True) as tar:
            for source_path, row in plans[lane]:
                tar.add(source_path, arcname=row["path"], recursive=False)
        archives.append({"lane": lane, "destination_account": target, "path": path.name, "bytes": path.stat().st_size,
                         "sha256": sha(path), "index_sha256": index["sha256"], "files": len(plans[lane])})
    baseline.results.commit()
    return {"passed": True, "archives": archives, "private_rgb_opened": 0, "new_gpu_inference": False}


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def worker(p, directory, hourly):
    return attempt(p, directory, "pack", 900, hourly, lambda: pack(p, directory))


@app.function(cpu=.125, memory=512, timeout=5400, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    baseline.results.reload()
    slots = [("controller", 5400, rates["controller"]), ("pack", 900, rates["cpu"])]
    control = DurableControl(directory, policy=p["identity"], seconds=5400, reserve=lambda: reserve_slots(p, directory, slots),
                             commit=baseline.results.commit, verify=lambda: source_gate(p))
    status = {"status": "running", "phase": "pack"}
    try:
        rows = control.run(["pack"], key=str, spawn=lambda _: worker.spawn(p, directory, rates["cpu"]).object_id,
                           get=lambda call, remaining: modal.FunctionCall.from_id(call).get(timeout=remaining), worker_seconds=900, width=1)
        baseline.results.reload()
        result = rows["pack"]
        assert result["passed"]
        baseline.write_json(Path(directory) / "result.json", result)
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1600])
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "1"
    stage, _ = closed("round20-mask-bank-resume")
    assert stage["result"]["passed"] and not stage["unresolved_started_reservations"]
    cfg = read(baseline.REPO / "configs/experiments/modal/round22-fitted-pack-v1.json")
    dirs = stage["result"]["artifact_directories"]
    local = {c: ROOT / ("round20-mask-bank-recovery" if c in ("can", "fabric") else "round20-mask-bank-resume") / c for c in cfg["categories"]}
    ref = read(ROOT / "round16-reference-recovery/result.json")["reference_directory"]
    old = ROOT / "round3-eight"
    p = {"contract": cfg, "mask_banks": {"directories": dirs, "replay_sha256": {c: sha(f / "replay.json") for c, f in local.items()}},
         "reference": {"directory": ref, "sha256": sha(baseline.REPO / "artifacts/modal/round16-reference/reference.json")},
         "pca": {"directory": read(old / "launch.json")["remote_directory"],
                 "metadata_sha256": {c: {n: sha(old / c / n) for n in ("fit.json", "normal.json")} for c in cfg["categories"]}},
         "checkpoints": read(ROOT / "preparation.json")["checkpoint_sha256"],
         "controls": read(ROOT / "round16-reference-export/launch.json")["payload"]["controls"]}
    p["sources"] = {n: sha(baseline.REPO / "scripts" / n) for n in ("modal_round22_pack.py", "modal_durable_control.py", "modal_round4_common.py", "modal_round14_common.py", "modal_round2_common.py", "modal_round16_scoring.py", "modal_head_common.py", "modal_baseline.py", "ad2_e21_fusion.py")}
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + cfg["budget_usd"] + cfg["egress_cap_usd"] + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    rates = {"cpu": 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (930 * rates["cpu"] + 5430 * rates["controller"]) / 3600
    assert planned <= cfg["budget_usd"] and not (ROOT / STUDY / "launch.json").exists()
    name = "configs/experiments/modal/round22-fitted-pack-v1.json"
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint(p)
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "egress_cap_usd": cfg["egress_cap_usd"], "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned}))
