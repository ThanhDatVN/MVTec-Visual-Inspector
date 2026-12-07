"""Original-process classic components; joint normal equality gates later public inference."""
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
app = modal.App("mvi-round36-original-classic", image=baseline.image)


def compute(cat, p, directory):
    from modal_full_models import category_index
    from modal_original_classic import run

    from inspector.runner import implementation_id

    assert implementation_id() == p["implementation_id"]
    _, index = category_index(p["bundles"]["classic"], cat)
    phase = p["contract"]["phase"]
    assert phase in ("validation", "test_public")
    records = index["records"][phase]
    if phase == "validation":
        records = records[:3]
    result = run(cat, p, directory, records, phase=phase, repeat=phase == "validation")
    baseline.write_json(Path(directory) / cat / "query.json", result)
    baseline.results.commit()
    return {k: result[k] for k in ("passed", "operational_only", "images", "load_seconds", "query_seconds", "model_identity")}


@app.function(gpu="A10", cpu=4, memory=32768, timeout=3600, volumes=baseline.mounts,
              env={"HF_HUB_OFFLINE": "1"}, min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def legacy_worker(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-query", p["contract"]["seconds"][cat], hourly, lambda: compute(cat, p, directory))


@app.function(gpu="A10", cpu=4, memory=32768, timeout=3600, volumes=baseline.mounts,
              env={"HF_HUB_OFFLINE": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def native_worker(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-query", p["contract"]["seconds"][cat], hourly, lambda: compute(cat, p, directory))


@app.function(cpu=.125, memory=512, timeout=18000, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    baseline.results.reload()
    cfg = p["contract"]
    slots = [("controller", cfg["controller_seconds"], rates["controller"])]
    slots += [(c + "-query", cfg["seconds"][c], rates["gpu"]) for c in cfg["categories"]]
    control = DurableControl(directory, policy=p["identity"], seconds=cfg["controller_seconds"],
                             reserve=lambda: reserve(p, directory, slots), commit=baseline.results.commit,
                             verify=lambda: source_gate(p))
    status = {"status": "running", "phase": cfg["phase"]}

    def persist():
        baseline.results.reload()
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.results.commit()

    try:
        fn = legacy_worker if cfg["lane"] == "legacy" else native_worker
        rows = control.run(cfg["categories"], key=lambda c: c + "-query",
                           spawn=lambda c: fn.with_options(timeout=cfg["seconds"][c]).spawn(c, p, directory, rates["gpu"]).object_id,
                           get=lambda call, remaining: modal.FunctionCall.from_id(call).get(timeout=remaining),
                           worker_seconds=max(cfg["seconds"].values()), width=2, after_batch=persist)
        assert all(r["passed"] for r in rows.values())
        baseline.results.reload()
        baseline.write_json(Path(directory) / "result.json", {"passed": True, "operational_only": True,
                            "categories": {c: rows[c + "-query"] for c in cfg["categories"]},
                            "joint_gate_still_required": True, "private_rgb_opened": 0})
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1200])
    persist()
    return status


@app.local_entrypoint()
def main(lane: str, phase: str = "validation"):
    from inspector.runner import implementation_id

    assert os.environ.get("MVI_MODAL_ACCOUNT") == "2" and lane in ("legacy", "native")
    assert phase in ("validation", "test_public")
    name = "configs/experiments/modal/round36-original-components-v1.json" if phase == "validation" else f"configs/experiments/modal/round38-{lane}-shadow-v1.json"
    original = read(baseline.REPO / name)
    cfg = {**original, "lane": lane}
    if phase == "validation":
        cfg["seconds"] = dict.fromkeys(cfg["categories"], cfg["seconds_per_category"])
    else:
        joint, _ = closed("round37-original-normal-join")
        assert joint["result"]["passed"] and cfg["phase"] == phase
    study = f"round36-{lane}-profile" if phase == "validation" else f"round38-{lane}-shadow"
    bridge, _ = closed("round24-classic-bridge")
    data, inp = closed("round27-public-data-account2")
    assert bridge["result"]["passed"] and data["result"]["passed"]
    sources = {n: sha(baseline.REPO / "scripts" / n) for n in ("modal_round36_components.py", "modal_original_classic.py", "modal_full_models.py",
               "modal_full_protocol.py", "modal_full_common.py", "modal_bank_checkpoint.py", "modal_round2_common.py", "modal_round14_common.py",
               "modal_durable_control.py", "modal_head_common.py", "modal_baseline.py", "modal_pilot.py", "ad2_e21_fusion.py")}
    pid = implementation_id()
    p = {"contract": cfg, "bundles": bridge["result"]["bundles"], "files": inp["files"], "data_root": inp["data_root"],
         "sources": sources, "implementation_id": pid,
         "model_identity": fingerprint({"lane": lane, "classic_bundle": bridge["result"]["bundles"]["classic"]["index_sha256"],
                                        "implementation_id": pid, "model_source": sources["modal_original_classic.py"]})}
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    pca = ROOT / "round30-pca-shadow"
    pca_hold = read(pca / "launch.json")["payload"]["contract"]["budget_usd"] if (pca / "launch.json").exists() and not (pca / "closeout.json").exists() else 0
    hold = cfg["overlap_hold_usd"] + pca_hold
    assert gross + cfg["budget_usd"] + hold + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert all(a["description"] in cfg["allowed_overlap"] for a in apps if a["description"].startswith("mvi-") and int(a["tasks"]))
    rates = {"gpu": float(live["gpu_hour_cost_a10g"]) + 4 * float(live["cpu_hour_cost"]) + 32 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (sum(s + 30 for s in cfg["seconds"].values()) * rates["gpu"] + (cfg["controller_seconds"] + 30) * rates["controller"]) / 3600
    assert planned <= cfg["budget_usd"] and not (ROOT / study / "launch.json").exists()
    assert original == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint(p)
    directory = "/results/" + study + "/" + p["identity"][:20]
    job = pipeline.with_options(timeout=cfg["controller_seconds"]).spawn(p, directory, rates)
    baseline.write_json(ROOT / study / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "overlap_hold_usd": hold, "open_pca_shadow_cap_usd": pca_hold, "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"study": study, "call_id": job.object_id, "planned_usd": planned}))
