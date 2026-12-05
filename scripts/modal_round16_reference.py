"""R51: immutable R20 maps, strong M02 masks and fitted retrieval banks."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz, verified
from modal_round2_common import frozen_baseline_paths
from modal_round4_common import attempt, reserve_slots
from modal_round14_common import read, sha

STUDY = "round16-reference-export"
ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def payload_for():
    if os.environ.get("MVI_MODAL_ACCOUNT") != "1":
        raise ValueError("use account1")
    old = read(ROOT / "round3-eight/launch.json")
    final = read(ROOT / "round3-eight/final-billing-and-apps.json")
    assert final["root_call"]["status"] == "completed" and all(final["source_checks"].values())
    cfg = read(baseline.REPO / "configs/experiments/modal/round16-reference-export-v1.json")
    mask_source = read(ROOT / "full-mask-screen/launch.json")["payload"]
    p = {"contract": cfg, "parent": old["remote_directory"], "parent_result_sha256": sha(ROOT / "round3-eight/result.json"),
         "evaluation_sha256": {c: sha(ROOT / "round3-eight" / c / "evaluation.json") for c in cfg["categories"]},
         "controls": old["payload"]["controls"],
         "mask_sources": {k: mask_source[k] for k in ("composition_contract", "old_composition")},
         "full_mask_directory": read(ROOT / "full-mask-screen/launch.json")["remote_directory"]}
    names = {"modal_round16_reference.py", "modal_round14_common.py", "modal_round4_common.py", "modal_round2_common.py",
             "modal_head_common.py", "modal_baseline.py", "ad2_e21_fusion.py", "server_export_submission.py"}
    p["sources"] = {n: sha(baseline.REPO / "scripts" / n) for n in names}
    p["identity"] = fingerprint(p)
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + cfg["budget_usd"] + cfg["transfer_egress_cap_usd"] + 2 <= 25
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    rates = {"cpu": 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    return p, rates, {"gross_before_usd": gross, "new_compute_cap_usd": .15, "new_transfer_cap_usd": .2,
                       "egress_gib_usd": float(live["egress_gib_cost"]), "reserve_usd": 2, "main_cap_usd": 25}


def export(p, directory):
    import cv2
    import numpy as np
    from ad2_e21_fusion import p95, quarter
    from PIL import Image

    from inspector.evaluate import SplitPredictions

    baseline.data.reload()
    cv2.setNumThreads(4)
    parent, out = Path("/results" + p["parent"]), Path(directory)
    assert sha(parent / "result.json") == p["parent_result_sha256"]
    result = {"categories": {}, "files": [], "scope": "Immutable public maps/masks/fitted banks; no new inference or quality tuning"}

    def copied(source, rel):
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        assert sha(target) == sha(source)
        row = {"path": rel, "sha256": sha(target), "bytes": target.stat().st_size}
        result["files"].append(row)
        return row

    def saved(rel, arrays, key):
        target = out / rel
        save_npz(target, arrays, key)
        row = {"path": rel, "key": key, "sha256": sha(target), "bytes": target.stat().st_size}
        result["files"].append(row)
        result["files"].append({"path": str(Path(rel).with_suffix(".json")).replace("\\", "/"),
                               "sha256": sha(target.with_suffix(".json")), "bytes": target.with_suffix(".json").stat().st_size})
        return row

    for cat in p["contract"]["categories"]:
        base, manifest, _, frozen = frozen_baseline_paths(cat, p["controls"][cat])
        folder = parent / cat
        assert sha(folder / "evaluation.json") == p["evaluation_sha256"][cat]
        evaluation = read(folder / "evaluation.json")
        dino_meta = read(frozen / "tiled_knn/bank/meta.json")
        assert sha(frozen / "tiled_knn/bank/bank.npz") == dino_meta["bank_sha256"]
        for name in ("bank.npz", "meta.json"):
            copied(frozen / "tiled_knn/bank" / name, cat + "/banks/dino/" + name)
        cnn_meta = read(folder / "native/bank-metadata.json")
        assert sha(folder / "native/bank.npz") == cnn_meta["bank_sha256"]
        for name in ("bank.npz", "bank.json", "bank-metadata.json"):
            copied(folder / "native" / name, cat + "/banks/native_cnn/" + name)
        dino = SplitPredictions.load(frozen / "tiled_knn", "validation", root=base / "data")
        cnn = SplitPredictions.load(folder / "native", "validation", root=base / "data")
        sig = manifest["reference"]["tiled_knn"]["spec"]["evaluation"]["smoothing_sigma"]
        dn = p95(dino, sig)
        cm = [quarter(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 4.)) for m in cnn.native_maps(0.)]
        cn = p95(replace(cnn, raw_maps=cm, input_sizes=list(cnn.native_sizes)), 0.)
        prior_calibration = read(folder / "mask-calibration.json")
        assert cn == prior_calibration["cnn_p95"] and dn == prior_calibration["dino_p95"]
        normal = read(folder / "normal.json")
        normals = {r["id"]: r for r in normal["records"]}
        dm = {i: quarter(a) / dn for i, a in zip(dino.ids, dino.native_maps(sig))}
        normal_rows = []
        for identity, a in zip(cnn.ids, cm):
            old = normals[identity]
            source = parent / old["path"]
            assert sha(source) == old["sha256"] and verified(source, old["key"])
            with np.load(source, allow_pickle=False) as z:
                pc = sum(z[f"layer{j}"] / normal["layer_p95"][j] for j in (0, 1)) / 2 / normal["aggregate_p95"]
            arrays = {"base": np.maximum(a / cn, dm[identity]), "pca": pc.astype(np.float32)}
            ref = saved(cat + "/validation/" + fingerprint(identity)[:24] + ".npz", arrays, fingerprint({"id": identity, "policy": p["identity"]}))
            normal_rows.append({"id": identity, "native": old["native"], "label": 0, "mask": None, **ref})
        if cat in p["mask_sources"]["composition_contract"]["categories"]:
            masks = Path("/results" + p["mask_sources"]["old_composition"]) / cat
        else:
            masks = Path("/results" + p["full_mask_directory"]) / "compositions" / cat / cat
        marker = read(masks / "category-complete.json")
        mask_order = [r["id"] for r in read(masks / "control/test_public.predictions.json")]
        public_rows = []
        for row in evaluation["records"]:
            source = parent / row["path"]
            assert sha(source) == row["sha256"] and verified(source, row["key"])
            with np.load(source, allow_pickle=False) as z:
                arrays = {"base": z["control"].copy(), "pca": z["pca"].copy(), "current": z["bounded"].copy()}
            assert np.array_equal(arrays["current"], arrays["base"] + .1 * np.clip(arrays["pca"] - 1, 0, 3) * (arrays["base"] >= 1))
            ref = saved(cat + "/test_public/" + fingerprint(row["id"])[:24] + ".npz", arrays,
                        fingerprint({"source": row["sha256"], "policy": p["identity"]}))
            index = mask_order.index(row["id"])
            rel = f"control/masks/{index:04d}.png"
            assert sha(masks / rel) == marker["files"][rel]
            with Image.open(masks / rel) as im:
                assert list(im.size) == row["native"] and set(np.unique(np.asarray(im))) <= {0, 255}
            binary = copied(masks / rel, cat + "/masks/" + fingerprint(row["id"])[:24] + ".png")
            public_rows.append({k: row[k] for k in ("id", "native", "label")} | {**ref, "binary": binary})
        result["categories"][cat] = {"normal": normal_rows, "public": public_rows, "metrics": evaluation["aupro_005"]["bounded"],
                                      "mask_metrics": marker["rows"]["control"], "mask_calibration": marker["audit"],
                                      "cnn_p95": cn, "dino_p95": dn, "dino_meta": dino_meta, "cnn_meta": cnn_meta}
        print(cat + ": controls, strong masks and banks exported", flush=True)
        baseline.results.commit()
    result["total_blob_bytes"] = sum(r["bytes"] for r in result["files"])
    baseline.write_json(out / "reference.json", result)
    baseline.results.commit()
    return {"passed": True, "categories": len(result["categories"]), "files": len(result["files"]), "total_blob_bytes": result["total_blob_bytes"]}


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def worker(p, directory, hourly):
    return attempt(p, directory, "export", 900, hourly, lambda: export(p, directory))


@app.function(cpu=.125, memory=512, timeout=2400, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    reserve_slots(p, directory, [("controller", 2400, rates["controller"]), ("export", 900, rates["cpu"])])
    status = {"status": "running", "phase": "export"}
    try:
        job = worker.spawn(p, directory, rates["cpu"])
        baseline.write_json(Path(directory) / "calls.json", {"export": job.object_id})
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.results.commit()
        result = job.get()
        baseline.results.reload()
        baseline.write_json(Path(directory) / "result.json", result)
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=str(exc)[:1400])
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    p, rates, audit = payload_for()
    planned = (930 * rates["cpu"] + 2430 * rates["controller"]) / 3600
    assert planned <= .15 and not (ROOT / STUDY / "launch.json").exists()
    name = "configs/experiments/modal/round16-reference-export-v1.json"
    assert read(baseline.REPO / name) == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint({k: v for k, v in p.items() if k != "identity"})
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned, "budget_guard": audit})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned}))
