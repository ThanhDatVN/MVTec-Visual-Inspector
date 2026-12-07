"""Profile original supplier backends without modifying any failed worker or tolerance."""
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
app = modal.App("mvi-round35-backend-profile", image=baseline.image)


def compute(cat, p, directory):
    import time

    import psutil
    import torch
    from modal_component_models import classic_models
    from modal_full_models import category_index, classic_predict
    from modal_full_protocol import relative_rms
    from modal_round16_scoring import array
    from modal_split_models import mining_models, mining_predict, pca_models, pca_predict

    from inspector.data.transforms import load_image

    os.chdir("/workspace")
    baseline.data.reload()
    lane, bundles = p["contract"]["lane"], p["bundles"]
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    if lane == "classic":
        models = classic_models(bundles["classic"], cat)
        root, index = category_index(bundles["classic"], cat)
        field = "base"
    elif lane == "pca":
        models = pca_models(bundles, cat, p["sources"])
        root, index = category_index(bundles["pca"], cat)
        field = "pca"
    else:
        models = mining_models(bundles, cat, p["sources"])
        root, index = category_index(bundles["hm"], cat)
        field = "hm"
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    records = index["records"]["validation"][:3]
    assert len(records) == 3 and all(r["label"] == 0 and "/validation/good/" in r["id"] for r in records)
    inputs = {r["path"]: r for r in p["files"][cat]}
    timings, errors = [], []
    maximum_rss = 0.
    for row in [*records, records[0]]:
        path = Path(p["data_root"]) / row["id"]
        assert sha(path) == inputs[row["id"]]["sha256"]
        image = load_image(path)
        assert [image.shape[1], image.shape[0]] == row["native"]
        torch.cuda.synchronize()
        tick = time.perf_counter()
        if lane == "classic":
            actual, mask = classic_predict(*models, image)
            assert mask.shape == image.shape[:2]
        else:
            actual = (pca_predict if lane == "pca" else mining_predict)(models, image)[field]
        torch.cuda.synchronize()
        timings.append(time.perf_counter() - tick)
        error = relative_rms(actual, array(root, row, field))
        assert error <= p["contract"]["maximum_relative_rms"][field], str({field: error})
        errors.append({"id": row["id"], "relative_rms": {field: error}})
        maximum_rss = max(maximum_rss, psutil.Process().memory_info().rss / 2**30)
    peak = torch.cuda.max_memory_allocated() / 2**30
    assert peak <= (20 if lane == "classic" else 60) and maximum_rss <= (28 if lane == "classic" else 60)
    result = {"passed": True, "load_seconds": load_seconds, "query_seconds": timings,
              "maximum_query_seconds": max(timings), "normal_relative_rms": errors,
              "maximum_observed_rss_gib": maximum_rss, "peak_vram_gib": peak,
              "backend": {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "cuda": torch.version.cuda},
              "private_rgb_opened": 0, "public_rgb_opened": 0, "optimizer_steps": 0}
    baseline.write_json(Path(directory) / cat / "profile.json", result)
    baseline.results.commit()
    return result


@app.function(gpu="A10", cpu=4, memory=32768, timeout=240, volumes=baseline.mounts,
              env={"HF_HUB_OFFLINE": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def classic_worker(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-profile", 240, hourly, lambda: compute(cat, p, directory))


@app.function(gpu="A100-80GB", cpu=4, memory=65536, timeout=240, volumes=baseline.mounts,
              env={"HF_HUB_OFFLINE": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def pca_worker(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-profile", 240, hourly, lambda: compute(cat, p, directory))


@app.function(gpu="H100", cpu=4, memory=65536, timeout=240, volumes=baseline.mounts,
              env={"HF_HUB_OFFLINE": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def mining_worker(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-profile", 240, hourly, lambda: compute(cat, p, directory))


@app.function(cpu=.125, memory=512, timeout=7200, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    baseline.results.reload()
    cfg = p["contract"]
    slots = [("controller", 7200, rates["controller"])] + [(c + "-profile", 240, rates["gpu"]) for c in cfg["categories"]]
    control = DurableControl(directory, policy=p["identity"], seconds=7200,
                             reserve=lambda: reserve(p, directory, slots), commit=baseline.results.commit,
                             verify=lambda: source_gate(p))
    status = {"status": "running", "phase": "original_backend_profile"}

    def persist():
        baseline.results.reload()
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.results.commit()

    try:
        fn = {"classic": classic_worker, "pca": pca_worker, "mining": mining_worker}[cfg["lane"]]
        rows = control.run(cfg["categories"], key=lambda c: c + "-profile",
                           spawn=lambda c: fn.spawn(c, p, directory, rates["gpu"]).object_id,
                           get=lambda call, remaining: modal.FunctionCall.from_id(call).get(timeout=remaining),
                           worker_seconds=240, width=2, after_batch=persist)
        assert all(r["passed"] for r in rows.values())
        baseline.results.reload()
        baseline.write_json(Path(directory) / "result.json", {"passed": True, "categories": {c: rows[c + "-profile"] for c in cfg["categories"]},
                            "private_rgb_opened": 0, "public_rgb_opened": 0, "old_failed_profiles_preserved": True})
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1200])
    persist()
    return status


@app.local_entrypoint()
def main(lane: str):
    name = "configs/experiments/modal/round35-backend-profiles-v1.json"
    original = read(baseline.REPO / name)
    assert lane in original["lanes"]
    cfg = {**original, **original["lanes"][lane], "lane": lane}
    account, study = cfg["account"], "round35-" + lane + "-profile"
    assert os.environ.get("MVI_MODAL_ACCOUNT") == str(account)
    if lane == "classic":
        fixed, _ = closed("round33-component-context")
        assert fixed["result"]["raw_component_gate_passed"]
    bridge_name = "round34-pca-bridge" if lane == "pca" else ("round24-classic-bridge" if lane == "classic" else "round24-teacher-bridge")
    bridge, _ = closed(bridge_name)
    data, inp = closed("round27-public-data-account" + str(account))
    assert bridge["result"]["passed"] and data["result"]["passed"]
    p = {"contract": cfg, "bundles": bridge["result"]["bundles"], "files": inp["files"], "data_root": inp["data_root"],
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in
                     ("modal_round35_profiles.py", "modal_component_models.py", "modal_split_models.py", "modal_full_models.py",
                      "modal_full_protocol.py", "modal_full_common.py", "modal_round2_common.py", "modal_round14_common.py",
                      "modal_durable_control.py", "modal_head_common.py", "modal_baseline.py", "modal_bank_checkpoint.py",
                      "modal_dinov3_7b_maps.py", "modal_round4_features.py", "modal_routing_gradient.py", "modal_context_reconstruction.py",
                      "modal_round7_nn.py", "modal_round16_scoring.py", "ad2_e21_fusion.py")}}
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    hold = .3 if lane == "classic" else 0
    assert gross + cfg["budget_usd"] + hold + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    active = [a for a in apps if a["description"].startswith("mvi-") and int(a["tasks"])]
    assert all(lane == "classic" and a["description"] == cfg["classic_allowed_overlap"] for a in active)
    key = {"classic": "a10g", "pca": "a100_80gb", "mining": "h100"}[lane]
    rates = {"gpu": float(live["gpu_hour_cost_" + key]) + 4 * float(live["cpu_hour_cost"]) + (32 if lane == "classic" else 64) * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (8 * 270 * rates["gpu"] + 7230 * rates["controller"]) / 3600
    assert planned <= cfg["budget_usd"] and not (ROOT / study / "launch.json").exists()
    assert original == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint(p)
    directory = "/results/" + study + "/" + p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(ROOT / study / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "bridge_hold_usd": hold, "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"study": study, "call_id": job.object_id, "planned_usd": planned}))
