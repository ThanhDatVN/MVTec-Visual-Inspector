"""Fetch only registered normal/public bytes for full-export shadow replay."""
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
app = modal.App("mvi-round27-public-data", image=baseline.image)


def fetch(cat, p):
    from modal_public_data import RangeReader, extract_public
    from PIL import Image

    baseline.data.reload()
    rows = p["files"][cat]
    root = Path(p["data_root"])
    assert all(Path(r["path"]).parts[:2] == (cat, r["split"]) and r["split"] in ("validation", "test_public") for r in rows)
    wanted = {r["path"]: r["sha256"] for r in rows}
    missing = any(not (root / name).is_file() or sha(root / name) != digest for name, digest in wanted.items())
    if missing:
        try:
            with RangeReader(p["urls"][cat]) as stream:
                extract_public(stream, root, wanted)
        except OSError as exc:
            raise RuntimeError("Official public transfer failed: " + type(exc).__name__) from None
    for row in rows:
        path = root / row["path"]
        assert path.stat().st_size == row["bytes"] and sha(path) == row["sha256"]
        with Image.open(path) as image:
            assert list(image.size) == row["native"]
    baseline.data.commit()
    return {"passed": True, "files": len(rows), "sha_verified": True, "private_rgb_opened": 0}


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
    status = {"status": "running", "phase": "public_fetch"}

    def persist():
        baseline.results.reload()
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.results.commit()

    try:
        rows = control.run(cats, key=lambda c: c + "-fetch", spawn=lambda c: worker.spawn(c, p, directory, rates["cpu"]).object_id,
                           get=lambda call, remaining: modal.FunctionCall.from_id(call).get(timeout=remaining),
                           worker_seconds=1200, width=2, after_batch=persist)
        assert all(r["passed"] for r in rows.values())
        baseline.results.reload()
        baseline.write_json(Path(directory) / "result.json", {"passed": True, "data_root": p["data_root"],
                            "categories": rows, "private_rgb_opened": 0})
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:500])
    persist()
    return status


@app.local_entrypoint()
def main():
    from PIL import Image

    name = "configs/experiments/modal/round27-public-data-v1.json"
    original = read(baseline.REPO / name)
    account = int(os.environ["MVI_MODAL_ACCOUNT"])
    assert account in original["accounts"]
    cfg = {**original, "account": account}
    study = "round27-public-data-account" + str(account)
    old = read(ROOT / "round3-eight/launch.json")["payload"]["manifests"]
    ref = read(baseline.REPO / "artifacts/modal/round16-reference/reference.json")["categories"]
    files = {}
    for cat in cfg["categories"]:
        ids = {r["id"] for group in ("normal", "public") for r in ref[cat][group]}
        rows = {}
        for entry in old[cat]["entries"]:
            if entry["id"] not in ids:
                continue
            for key, digest in (("id", "sha256"), ("mask", "mask_sha256")):
                rel = entry[key]
                if rel is None:
                    continue
                path = baseline.REPO / "data/raw/mvtec_ad2" / rel
                with Image.open(path) as image:
                    size = list(image.size)
                rows[rel] = {"path": rel, "sha256": entry[digest], "bytes": path.stat().st_size,
                             "native": size, "split": entry["split"]}
        assert len([r for r in rows.values() if "/ground_truth/" not in r["path"]]) >= len(ids)
        files[cat] = list(rows.values())
    p = {"contract": cfg, "files": files, "urls": {c: old[c]["source_archive"]["url"] for c in cfg["categories"]},
         "data_root": "/data/full-public", "sources": {n: sha(baseline.REPO / "scripts" / n) for n in
                     ("modal_round27_data.py", "modal_public_data.py", "modal_full_common.py", "modal_round2_common.py",
                      "modal_round14_common.py", "modal_durable_control.py", "modal_head_common.py", "modal_baseline.py")}}
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + cfg["budget_usd"] + cfg["overlap_hold_usd"] + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert all(a["description"] == cfg["allowed_overlap"] for a in apps if a["description"].startswith("mvi-") and int(a["tasks"]))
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
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "bridge_hold_usd": cfg["overlap_hold_usd"], "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"study": study, "call_id": job.object_id, "planned_usd": planned}))
