"""Recover CPU scores and complete all-eight seed evidence without repeating GPU work."""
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

STUDY = "round26-seed-score-recovery"
ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def prepare(p, directory):
    from modal_round25_known_seeds import prepare as known_prepare

    parent = Path("/results" + p["query_parent"]["directory"])
    for rel, digest in p["query_parent"]["metadata_sha256"].items():
        source = parent / rel
        assert sha(source) == digest
        value = read(source)
        if rel.endswith(("normal.json", "calibration.json")):
            assert value["passed"]
        baseline.write_json(Path(directory) / rel, value)
    baseline.results.commit()
    return known_prepare(p["known_payload"], directory)


def score(task, p, directory):
    cat, _seed = task
    if cat in p["contract"]["known_categories"]:
        from modal_round25_known_seeds import cached_score
        return cached_score(task, p["known_payload"], directory)
    import modal_round16_scoring as arrays
    from modal_round19_scoring import score as frozen_score

    original = arrays.array

    def redirected(root, row, field):
        if Path(root) == Path(directory):
            root = Path("/results" + p["query_parent"]["directory"])
        return original(root, row, field)

    arrays.array = redirected
    try:
        result = frozen_score(task, p["new_payload"], directory)
        if task == ("can", 2):
            assert result == p["query_parent"]["can_seed2"]
        return result
    finally:
        arrays.array = original


@app.function(cpu=4, memory=16384, timeout=300, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def normal_worker(p, directory, hourly):
    return attempt(p, directory, "prepare", 300, hourly, lambda: prepare(p, directory))


@app.function(cpu=4, memory=32768, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def score_worker(task, p, directory, hourly):
    return attempt(p, directory, f"{task[0]}-s{task[1]}-score", 900, hourly, lambda: score(task, p, directory))


@app.function(cpu=.125, memory=512, timeout=12000, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    from modal_round19_scoring import verdict

    baseline.results.reload()
    cfg = p["contract"]
    tasks = [(cat, seed) for cat in cfg["categories"] for seed in (1, 2)]
    slots = [("controller", 12000, rates["controller"]), ("prepare", 300, rates["normal"])]
    slots += [(f"{c}-s{s}-score", 900, rates["score"]) for c, s in tasks]
    control = DurableControl(directory, policy=p["identity"], seconds=12000,
                             reserve=lambda: reserve(p, directory, slots), commit=baseline.results.commit,
                             verify=lambda: source_gate(p))
    status = {"status": "running", "phase": "prepare"}

    def persist():
        baseline.results.reload()
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.results.commit()

    def get(call, remaining):
        value = modal.FunctionCall.from_id(call).get(timeout=remaining)
        assert value["passed"]
        return value

    try:
        control.run(["prepare"], key=str, spawn=lambda _: normal_worker.spawn(p, directory, rates["normal"]).object_id,
                    get=get, worker_seconds=300, width=1, after_batch=persist)
        status["phase"] = "score"
        persist()
        rows = control.run(tasks, key=lambda t: f"{t[0]}-s{t[1]}-score",
                           spawn=lambda t: score_worker.spawn(t, p, directory, rates["score"]).object_id,
                           get=get, worker_seconds=900, width=2, after_batch=persist)
        by_seed = {str(s): {c: rows[f"{c}-s{s}-score"] for c in cfg["categories"]} for s in (1, 2)}
        all_cfg = {**p["new_payload"]["contract"], "categories": cfg["categories"]}
        full = {s: verdict(values, all_cfg) for s, values in by_seed.items()}
        extension = {s: verdict({c: values[c] for c in cfg["new_categories"]}, p["new_payload"]["contract"]) for s, values in by_seed.items()}
        result = {"passed": all(v["passed"] for v in [*full.values(), *extension.values()]), "seeds": by_seed,
                  "all_eight_gates": full, "six_extension_gates": extension,
                  "can_seed2_replayed_exactly": True, "failed_parent_preserved": True,
                  "gpu_inference_repeated": False, "deployment_seed": 0,
                  "best_seed_or_category_switching": False, "private_submission": False, "production_promotion": False}
        baseline.write_json(Path(directory) / "result.json", result)
        status.update(status="completed", phase="result", passed=result["passed"])
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1600])
    persist()
    return status


@app.local_entrypoint()
def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "4"
    failed, old = closed("round19-confirm-screen")
    family, known = closed("round21-composition-family")
    legacy, _ = closed("round14-seed-screen")
    assert failed["receipt"]["root_call"]["phase"] == "score" and failed["result"] is None
    cfg = read(baseline.REPO / "configs/experiments/modal/round26-seed-score-recovery-v1.json")
    assert family["result"]["selected_recipe"] == cfg["required_recipe"]
    fields = ("reference_transfer", "manifests", "data_root", "expected_controls", "all_categories", "selected_recipe", "contract")
    new = {k: old[k] for k in fields}
    source, ref = ROOT / "round14-seed-screen", ROOT / "round18-complement-screen"
    known.update(contract=read(baseline.REPO / "configs/experiments/modal/round25-known-seeds-v1.json"),
                 all_categories=cfg["known_categories"], data_root=known["known_data_root"], selected_recipe=cfg["required_recipe"],
                 expected_controls={c: known["parent"]["metrics"][c] for c in cfg["known_categories"]},
                 reference_parent={"directory": read(ref / "launch.json")["remote_directory"],
                                   "calibration_sha256": {c: sha(ref / c / "calibration.json") for c in cfg["known_categories"]}},
                 known_query={"directory": read(source / "launch.json")["remote_directory"],
                              "sha256": {c: {n: sha(source / c / n) for n in ("normal.json", "inference.json")} for c in cfg["known_categories"]},
                              "metrics": {c: legacy["result"]["categories"][c]["aupro_005"] for c in cfg["known_categories"]}})
    known = {k: known[k] for k in (*fields, "reference_parent", "known_query")}
    parent = ROOT / "round19-confirm-screen"
    rels = [c + "/" + n for c in cfg["new_categories"] for n in ("normal.json", "inference.json", "calibration.json")]
    rels += [f"seed{s}/{c}/calibration.json" for c in cfg["new_categories"] for s in (1, 2)]
    for cat in cfg["new_categories"]:
        n, q = read(parent / cat / "normal.json"), read(parent / cat / "inference.json")
        assert n["passed"] and n["weights_sha256"] == q["weights_sha256"] and q["optimizer_steps"] == 0
    p = {"contract": cfg, "new_payload": new, "known_payload": known,
         "query_parent": {"directory": read(parent / "launch.json")["remote_directory"],
                          "metadata_sha256": {rel: sha(parent / rel) for rel in rels},
                          "can_seed2": read(parent / "seed2/can/evaluation.json"),
                          "unresolved_started_reservations": failed["unresolved_started_reservations"]},
         "sources": old["sources"]}
    for name in ("modal_round26_recovery.py", "modal_round25_known_seeds.py", "modal_full_common.py"):
        p["sources"][name] = sha(baseline.REPO / "scripts" / name)
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + cfg["budget_usd"] + 1.25 + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    rates = {"normal": 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"]),
             "score": 4 * float(live["cpu_hour_cost"]) + 32 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (330 * rates["normal"] + 16 * 930 * rates["score"] + 12030 * rates["controller"]) / 3600
    assert planned <= cfg["budget_usd"] and not (ROOT / STUDY / "launch.json").exists()
    name = "configs/experiments/modal/round26-seed-score-recovery-v1.json"
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint(p)
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "source_egress_cap_usd": 1.25,
                                         "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned}))
