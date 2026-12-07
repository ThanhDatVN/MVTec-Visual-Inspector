"""R55 conditional paired seed1/2 fit, with the existing measured four-head cache bound."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_extension_protocol import fit_timeout
from modal_head_common import fingerprint
from modal_round14_common import attempt, read, sha
from modal_round16_common import CATEGORIES, STUDIES, closed, run_pipeline
from modal_round16_training import fit

STUDY = "round19-paired-fit"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def make_payload():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "4"
    closed("round18-complement-screen")
    stage, p = closed("round16-normal-profile")
    cfg = read(baseline.REPO / "configs/experiments/modal/round19-paired-fit-v1.json")
    assert cfg["categories"] == CATEGORIES and cfg["budget_usd"] == 4.5 and cfg["execution"]["worker_seconds"] == 480
    assert len(stage["result"]["categories"]) == 6
    profiles = {c: read(STUDIES / "round16-normal-profile" / c / "profile.json") for c in CATEGORIES}
    assert cfg["derived_timeout_seconds"] == {c: fit_timeout(r) for c, r in profiles.items()}
    p.update(contract=cfg, design=cfg["design"], profile_records={c: r["cache"]["records"] for c, r in profiles.items()},
             profile_parent={"directory": read(STUDIES / "round16-normal-profile/launch.json")["remote_directory"],
                             "sha256": {c: sha(STUDIES / "round16-normal-profile" / c / "profile.json") for c in CATEGORIES}})
    for name in ("modal_round19_fit.py", "modal_round16_training.py"):
        p["sources"][name] = sha(baseline.REPO / "scripts" / name)
    p["identity"] = fingerprint({k: v for k, v in p.items() if k != "identity"})
    workspace = modal.Workspace.from_context()
    gross, live = float(workspace.billing.summary().metered_cost), workspace.billing.rates()
    assert gross + 4.5 + 10.75 + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    rates = {"cpu": 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"]),
             "gpu": float(live["gpu_hour_cost_h100"]) + 4 * float(live["cpu_hour_cost"]) + 64 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    return p, rates, {"gross_before_usd": gross, "new_cap_usd": 4.5, "remaining_screen_envelope_usd": 10.75,
                       "reserve_usd": 2, "main_cap_usd": 30}


@app.function(gpu="H100!", cpu=4, memory=65536, timeout=480, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def worker(cat, p, directory, hourly):
    def run():
        source = Path("/results" + p["profile_parent"]["directory"]) / cat / "profile.json"
        assert sha(source) == p["profile_parent"]["sha256"][cat] and read(source)["passed"]
        return fit(cat, p, directory)

    return attempt(p, directory, cat + "-fit", 480, hourly, run)


@app.function(cpu=.125, memory=512, timeout=10800, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    return run_pipeline(p, directory, rates, worker, "fit", gpu=True)


@app.local_entrypoint()
def main():
    p, rates, audit = make_payload()
    planned = (6 * 510 * rates["gpu"] + 10830 * rates["controller"]) / 3600
    assert planned <= 4.5 and not (STUDIES / STUDY / "launch.json").exists()
    name = "configs/experiments/modal/round19-paired-fit-v1.json"
    assert p["contract"] == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint({k: v for k, v in p.items() if k != "identity"})
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(STUDIES / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned, "budget_guard": audit})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned}))
