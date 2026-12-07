"""Exact private RGB staging, independent of inference and fusion acceptance."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_durable_control import DurableControl
from modal_full_common import attempt, reserve
from modal_head_common import fingerprint
from modal_round14_common import read, sha, source_gate

ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-round40-private-data", image=baseline.image)


def fetch(cat, p):
    from modal_private_data import extract_registered
    from modal_public_data import RangeReader
    from PIL import Image

    baseline.data.reload()
    rows, root = p["records"][cat], Path(p["data_root"])
    assert all(Path(r["id"]).parts[0] == cat for r in rows)
    missing = [r for r in rows if not (root / r["id"]).is_file() or sha(root / r["id"]) != r["input_sha256"]]
    if missing:
        try:
            with RangeReader(p["urls"][cat]) as stream:
                extract_registered(stream, root, missing)
        except OSError as exc:
            raise RuntimeError("Official private RGB transfer failed: " + type(exc).__name__) from None
    for r in rows:
        path = root / r["id"]
        assert path.stat().st_size == r["bytes"] and sha(path) == r["input_sha256"]
        with Image.open(path) as image:
            assert list(image.size) == r["native"] and image.mode in ("RGB", "L")
    baseline.data.commit()
    return {"passed": True, "images": len(rows), "sha_bytes_headers_verified": True,
            "private_gt_opened": 0, "private_features_computed": 0}


@app.function(cpu=4, memory=8192, timeout=1200, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def worker(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-fetch", 1200, hourly, lambda: fetch(cat, p))


@app.function(cpu=.125, memory=512, timeout=7200, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    baseline.results.reload()
    cats = p["contract"]["categories"]
    slots = [("controller", 7200, rates["controller"])] + [(c + "-fetch", 1200, rates["cpu"]) for c in cats]
    control = DurableControl(directory, policy=p["identity"], seconds=7200,
                             reserve=lambda: reserve(p, directory, slots), commit=baseline.results.commit,
                             verify=lambda: source_gate(p))
    status = {"status": "running", "phase": "private_rgb_staging"}

    def persist():
        baseline.results.reload()
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.results.commit()

    try:
        rows = control.run(cats, key=lambda c: c + "-fetch", spawn=lambda c: worker.spawn(c, p, directory, rates["cpu"]).object_id,
                           get=lambda call, remaining: modal.FunctionCall.from_id(call).get(timeout=remaining),
                           worker_seconds=1200, width=2, after_batch=persist)
        assert all(r["passed"] for r in rows.values()) and sum(r["images"] for r in rows.values()) == 4090
        baseline.results.reload()
        baseline.write_json(Path(directory) / "result.json", {"passed": True, "data_root": p["data_root"], "images": 4090,
                            "categories": rows, "private_gt_opened": 0, "private_features_computed": 0})
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:800])
    persist()
    return status


@app.local_entrypoint()
def main():
    name = "configs/experiments/modal/round40-private-data-v1.json"
    original = read(baseline.REPO / name)
    account = int(os.environ["MVI_MODAL_ACCOUNT"])
    assert account in original["accounts"]
    cfg = {**original, "account": account}
    study = "round40-private-data-account" + str(account)
    manifest = baseline.REPO / "artifacts/private-export/input-manifest.json"
    rows = read(manifest)["records"]
    assert len(rows) == 4090 and len({r["id"] for r in rows}) == 4090
    records = {c: [{**r, "bytes": (baseline.REPO / "data/raw/mvtec_ad2" / r["id"]).stat().st_size}
                   for r in rows if r["category"] == c] for c in cfg["categories"]}
    old = read(ROOT / "round3-eight/launch.json")["payload"]["manifests"]
    p = {"contract": cfg, "records": records, "input_manifest_sha256": sha(manifest), "data_root": "/data/full-private",
         "urls": {c: old[c]["source_archive"]["url"] for c in cfg["categories"]},
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in ("modal_round40_private_data.py", "modal_private_data.py",
                     "modal_public_data.py", "modal_full_common.py", "modal_round2_common.py", "modal_round14_common.py",
                     "modal_durable_control.py", "modal_head_common.py", "modal_baseline.py")}}
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    pca = ROOT / "round30-pca-shadow"
    hold = read(pca / "launch.json")["payload"]["contract"]["budget_usd"] if account == 2 and not (pca / "closeout.json").exists() else 0
    assert gross + cfg["budget_usd"] + hold + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert all(a["description"] in cfg["allowed_overlap"] for a in apps if a["description"].startswith("mvi-") and int(a["tasks"]))
    rates = {"cpu": 4 * float(live["cpu_hour_cost"]) + 8 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (8 * 1230 * rates["cpu"] + 7230 * rates["controller"]) / 3600
    assert planned <= cfg["budget_usd"] and not (ROOT / study / "launch.json").exists()
    assert original == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint(p)
    directory = "/results/" + study + "/" + p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(ROOT / study / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "open_pca_hold_usd": hold,
                                         "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"study": study, "call_id": job.object_id, "planned_usd": planned}))
