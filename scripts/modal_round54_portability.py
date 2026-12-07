"""Normal/public fixture qualification on the additional owned classic workspace."""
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
from report_round11 import closed

ROOT = baseline.REPO / "reports/studies/modal"
STUDY = "round54-classic-owner-portability"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def compute(cat, p):
    import numpy as np
    from modal_component_models import classic_models
    from modal_deployment_equivalence import compare_base
    from modal_full_models import category_index, classic_predict
    from modal_round16_scoring import array
    from PIL import Image

    from inspector.data.transforms import load_image

    baseline.data.reload()
    models = classic_models(p["bundles"]["classic"], cat)
    root, index = category_index(p["bundles"]["classic"], cat)
    lookup = {r["id"]: r for phase in ("validation", "test_public") for r in index["records"][phase]}
    checks = []
    for fixture in p["fixtures"][cat]:
        row = lookup[fixture["id"]]
        image_path = Path(p["fixture_root"]) / row["id"]
        assert sha(image_path) == fixture["sha256"]
        image = load_image(image_path)
        assert [image.shape[1], image.shape[0]] == row["native"]
        base, mask = classic_predict(*models, image)
        check = compare_base(base, array(root, row, "base"), row["native"])
        assert check["relative_rms"] <= 1e-5 and check["native_float16_maximum_ulp"] <= 1, str(check)
        normal = "/validation/" in row["id"]
        assert not normal or check["fusion_gate_changed_pixels"] == 0
        if not normal:
            binary = row["binary"]
            assert sha(root / binary["path"]) == binary["sha256"]
            with Image.open(root / binary["path"]) as original:
                assert np.array_equal(np.asarray(original) > 0, mask)
        checks.append({"id": row["id"], **check, "public_mask_pixels_equal": not normal})
    return {"passed": True, "checks": checks, "model_identity": p["model_identity"], "private_rgb_opened": 0}


@app.function(gpu="A10", cpu=4, memory=32768, timeout=120, volumes=baseline.mounts,
              env={"HF_HUB_OFFLINE": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def worker(cat, p, directory, hourly):
    result = attempt(p, directory, cat + "-port", 120, hourly, lambda: compute(cat, p))
    baseline.write_json(Path(directory) / cat / "query.json", result)
    baseline.results.commit()
    return result


@app.function(cpu=.125, memory=512, timeout=2400, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    baseline.results.reload()
    cats = p["contract"]["categories"]
    slots = [("controller", 2400, rates["controller"])] + [(c + "-port", 120, rates["gpu"]) for c in cats]
    control = DurableControl(directory, policy=p["identity"], seconds=2400, reserve=lambda: reserve(p, directory, slots),
                             commit=baseline.results.commit, verify=lambda: source_gate(p))
    status = {"status": "running", "phase": "portability"}
    try:
        rows = control.run(cats, key=lambda c: c + "-port", spawn=lambda c: worker.spawn(c, p, directory, rates["gpu"]).object_id,
                           get=lambda call, remaining: modal.FunctionCall.from_id(call).get(timeout=remaining),
                           worker_seconds=120 + p["contract"].get("queue_allowance_seconds", 0), width=2)
        assert all(r["passed"] for r in rows.values())
        baseline.results.reload()
        baseline.write_json(Path(directory) / "result.json", {"passed": True, "categories": rows, "private_rgb_opened": 0,
                            "images": sum(len(r["checks"]) for r in rows.values()), "model_identity": p["model_identity"]})
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1000])
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "4"
    name = "configs/experiments/modal/round54-classic-owner-portability-v1.json"
    cfg = read(baseline.REPO / name)
    assets, _ = closed("round57-classic-account4")
    qualified, source = closed("round47-proxy-normal")
    assert assets["result"]["passed"] and qualified["result"]["passed"]
    fixtures = {}
    for cat in cfg["categories"]:
        index = read(ROOT / "round22-fitted-pack/staging/classic" / cat / "index.json")
        ids = [r["id"] for phase in ("validation", "test_public") for r in index["records"][phase][:3]]
        source_rows = {r["path"]: r for r in source["files"][cat]}
        fixtures[cat] = [{"id": i, "sha256": source_rows[i]["sha256"]} for i in ids]
    p = {"contract": cfg, "bundles": assets["result"]["bundles"], "fixtures": fixtures, "fixture_root": "/data/proxy-portability-rgb",
         "model_identity": source["model_identity"],
         "sources": {**source["sources"], "modal_round54_portability.py": sha(__file__)}}
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + cfg["budget_usd"] + 6.27 + .6 + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    rates = {"gpu": float(live["gpu_hour_cost_a10g"]) + 4 * float(live["cpu_hour_cost"]) + 32 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (1200 * rates["gpu"] + 2430 * rates["controller"]) / 3600
    assert planned <= cfg["budget_usd"] and not (ROOT / STUDY / "launch.json").exists()
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    # Upload only 48 registered public/normal PNGs via the data volume, never
    # the image build context. Verify local bytes against the original manifest.
    volume = modal.Volume.from_name("mvi-research-data")
    with volume.batch_upload() as upload:
        for rows in fixtures.values():
            for row in rows:
                path = baseline.REPO / "data/raw/mvtec_ad2" / row["id"]
                assert sha(path) == row["sha256"]
                upload.put_file(path, p["fixture_root"].removeprefix("/data") + "/" + row["id"])
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint(p)
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "future_compute_hold_usd": 6.27, "egress_hold_usd": .6,
                                         "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned, "uploaded_public_normal_originals": 48}))
