"""Join original-process classic fields on CPU; public replay retains strict failure facts."""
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
app = modal.App("mvi-round42-classic-join", image=baseline.image)


def compute(cat, p, directory):
    import shutil

    import numpy as np
    from modal_deployment_equivalence import compare_base
    from modal_full_models import category_index
    from modal_head_common import save_npz
    from modal_round16_scoring import array

    phase = p["contract"]["phase"]
    roots, docs = {}, {}
    for lane in ("legacy", "native"):
        parent = p["parents"][lane]
        roots[lane] = Path("/results" + parent["directory"])
        path = roots[lane] / cat / "query.json"
        assert sha(path) == parent["metadata_sha256"][cat]
        docs[lane] = read(path)
        assert docs[lane]["passed"] and docs[lane]["model_identity"] == parent["model_identity"]
    assert [r["id"] for r in docs["legacy"]["records"]] == [r["id"] for r in docs["native"]["records"]]
    original_root, index = category_index(p["bundles"]["classic"], cat)
    golden = {r["id"]: r for r in index["records"]["test_public"]} if phase == "public" else {}
    output, checks = [], []
    for a, b in zip(docs["legacy"]["records"], docs["native"]["records"]):
        assert a["native"] == b["native"] and a["input_sha256"] == b["input_sha256"]
        base = np.maximum(array(roots["legacy"], a, "dino"), array(roots["native"], b, "native_cnn"))
        fields = {"base": base}
        if phase == "public":
            expected = golden[a["id"]]
            assert expected["native"] == a["native"] and expected["label"] == a["label"]
            fields["original_base"] = array(original_root, expected, "base")
            checks.append({"id": a["id"], **compare_base(base, fields["original_base"], a["native"])})
        key = fingerprint({"model": p["model_identity"], "id": a["id"], "input_sha256": a["input_sha256"]})
        suffix = fingerprint(a["id"])[:24]
        rel = cat + "/joined/" + suffix + ".npz"
        save_npz(Path(directory) / rel, fields, key)
        binary = a["binary"]
        assert sha(roots["legacy"] / binary["path"]) == binary["sha256"]
        # Keep the actual validated PNG in the join's output directory.
        rel_mask = cat + "/masks/" + suffix + ".png"
        target = Path(directory) / rel_mask
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(roots["legacy"] / binary["path"], target)
        output.append({**{k: a[k] for k in ("id", "native", "input_sha256")}, "path": rel, "key": key,
                       "sha256": sha(Path(directory) / rel), "binary": {"path": rel_mask, "sha256": sha(target)}})
    passed = all(r["relative_rms"] <= 1e-5 and r["native_float16_maximum_ulp"] <= 1 for r in checks)
    doc = {"passed": passed, "records": output, "images": len(output), "checks": checks,
           "historical_1e7_gate_passed": all(r["historical_1e7_gate_passed"] for r in checks),
           "model_identity": p["model_identity"], "joint_public_quality_still_required": phase == "public",
           "private_gt_opened": 0}
    baseline.write_json(Path(directory) / cat / "query.json", doc)
    baseline.results.commit()
    return {"passed": passed, "images": len(output), "query_metadata_sha256": sha(Path(directory) / cat / "query.json")}


@app.function(cpu=4, memory=16384, timeout=600, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def worker(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-join", 600, hourly, lambda: compute(cat, p, directory))


@app.function(cpu=.125, memory=512, timeout=3600, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    baseline.results.reload()
    cfg = p["contract"]
    slots = [("controller", 3600, rates["controller"])] + [(c + "-join", 600, rates["cpu"]) for c in cfg["categories"]]
    control = DurableControl(directory, policy=p["identity"], seconds=3600,
                             reserve=lambda: reserve(p, directory, slots), commit=baseline.results.commit,
                             verify=lambda: source_gate(p))
    status = {"status": "running", "phase": "join"}

    def persist():
        baseline.results.reload()
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.results.commit()

    try:
        rows = control.run(cfg["categories"], key=lambda c: c + "-join", spawn=lambda c: worker.spawn(c, p, directory, rates["cpu"]).object_id,
                           get=lambda call, remaining: modal.FunctionCall.from_id(call).get(timeout=remaining),
                           worker_seconds=600, width=2, after_batch=persist)
        baseline.results.reload()
        baseline.write_json(Path(directory) / "result.json", {"passed": all(r["passed"] for r in rows.values()),
                            "images": sum(r["images"] for r in rows.values()), "categories": rows,
                            "model_identity": p["model_identity"], "field": "base", "phase": cfg["phase"],
                            "private_gt_opened": 0, "combined_quality_still_required": cfg["phase"] == "public"})
        status.update(status="completed", phase="result", passed=all(r["passed"] for r in rows.values()))
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:800])
    persist()
    return status


@app.local_entrypoint()
def main(phase: str = "public"):
    assert phase in ("public", "private") and os.environ.get("MVI_MODAL_ACCOUNT") == "2"
    name = "configs/experiments/modal/round42-classic-join-v1.json"
    original = read(baseline.REPO / name)
    cfg = {**original, "phase": phase}
    parents, bundles = {}, None
    for lane in ("legacy", "native"):
        study = "round38-" + lane + "-shadow" if phase == "public" else "round45-" + lane + "-private"
        report, source = closed(study)
        assert report["result"]["passed"]
        folder = ROOT / study
        parents[lane] = {"directory": read(folder / "launch.json")["remote_directory"], "model_identity": source["model_identity"],
                         "metadata_sha256": {c: sha(folder / c / "query.json") for c in cfg["categories"]}}
        bundles = source["bundles"]
    p = {"contract": cfg, "parents": parents, "bundles": bundles,
         "model_identity": fingerprint({"parents": {n: r["model_identity"] for n, r in parents.items()}, "join": sha(__file__)}),
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in ("modal_round42_join.py", "modal_deployment_equivalence.py",
                     "modal_full_models.py", "modal_full_protocol.py", "modal_full_common.py", "modal_round2_common.py", "modal_round14_common.py",
                     "modal_round16_scoring.py", "modal_durable_control.py", "modal_head_common.py", "modal_baseline.py")}}
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + cfg["budget_usd"] + cfg["future_other_hold_usd"] + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    rates = {"cpu": 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (8 * 630 * rates["cpu"] + 3630 * rates["controller"]) / 3600
    study = "round42-" + phase + "-join"
    assert planned <= cfg["budget_usd"] and not (ROOT / study / "launch.json").exists()
    assert original == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint(p)
    directory = "/results/" + study + "/" + p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(ROOT / study / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"],
                                         "future_other_hold_usd": cfg["future_other_hold_usd"], "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"study": study, "call_id": job.object_id, "planned_usd": planned}))
