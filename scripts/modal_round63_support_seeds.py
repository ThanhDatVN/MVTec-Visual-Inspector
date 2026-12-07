"""CPU-only seed confirmation of the globally fixed R61 gate winner."""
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
from modal_pca_native_fusion_report import decision
from modal_round14_common import read, sha, source_gate

STUDY = "round63-support-seeds"
ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def compute(task, p, directory):
    import cv2
    import numpy as np
    from modal_pca_native_fusion import accumulators, finish
    from modal_round16_scoring import array, reference
    from PIL import Image
    from research_support_gates import compose

    from inspector.models.base import postprocess_map

    cv2.setNumThreads(4)
    cat, seed = task
    old, cfg = p["parent_payload"], p["contract"]
    known = cat in old["contract"]["known_categories"]
    context = old["known_payload"] if known else old["new_payload"]
    root, ref = reference(context)
    rows = ref["categories"][cat]["public"]
    metadata_root = Path("/results" + p["parent_directory"])
    normal_path = metadata_root / f"seed{seed}" / cat / "calibration.json"
    query_path = metadata_root / cat / "inference.json"
    for path in (normal_path, query_path):
        assert sha(path) == p["metadata_sha256"][path.relative_to(metadata_root).as_posix()]
    tail = read(normal_path)["tails"]["mean_hm"]
    head_rows = read(query_path)["records"]
    assert [r["id"] for r in head_rows] == [r["id"] for r in rows]
    head_root = Path("/results" + (old["known_payload"]["known_query"]["directory"] if known else old["query_parent"]["directory"]))
    entries = {r["id"]: r for r in context["manifests"][cat]["entries"]}
    expected = p["parent_result"]["seeds"][str(seed)][cat]["aupro_005"]
    data_root = Path(context["data_root"]) / cat / "data"
    metrics = {}
    mask_match = True
    for phase in ("hard_replay", "candidate"):
        names = ("hard_f16",) if phase == "hard_replay" else ("ungated_f32", "ungated_f16")
        acc = {n: accumulators(rows) for n in names}
        counts = {s: np.zeros(7, np.int64) for s in ("all", "regular", "shift")}
        for i, (row, head_row) in enumerate(zip(rows, head_rows)):
            base, pca = [array(root, row, f) for f in ("base", "pca")]
            hm = array(head_root, head_row, f"mean_hm_s{seed}")
            entry, size = entries[row["id"]], tuple(row["native"])
            assert entry["split"] == "test_public"
            if entry["mask"]:
                path = data_root / entry["mask"]
                assert sha(path) == entry["mask_sha256"]
                with Image.open(path) as image:
                    truth = np.asarray(image.convert("L")) > 0
            else:
                truth = np.zeros((size[1], size[0]), bool)
            mode = "hard" if phase == "hard_replay" else cfg["mode"]
            native = postprocess_map(compose(base, pca, hm, tail, mode), input_size=size, native_size=size, sigma=0.)
            quantized = native.astype(np.float16).astype(np.float32)
            assert np.isfinite(quantized).all()
            subsets = ("all", "regular" if row["id"].endswith("_regular.png") else "shift")
            for name in names:
                for subset in subsets:
                    acc[name][subset].add(quantized if name.endswith("f16") else native, truth)
            if phase == "hard_replay":
                binary = row["binary"]
                path = root / binary["path"]
                assert sha(path) == binary["sha256"]
                with Image.open(path) as image:
                    mask = np.asarray(image) > 0
                assert mask.shape == truth.shape
                alarm, label = bool(mask.any()), bool(row["label"])
                numbers = [np.sum(mask & truth), np.sum(mask & ~truth), np.sum(~mask & truth),
                           alarm and label, alarm and not label, not alarm and label, not alarm and not label]
                for subset in subsets:
                    counts[subset] += numbers
            if i % 80 == 0:
                print(f"{cat}/s{seed}/{phase}: {i + 1}/{len(rows)}", flush=True)
        metrics.update({n: finish(a) for n, a in acc.items()})
        if phase == "hard_replay":
            replay_error = max(abs(metrics["hard_f16"][s] - expected["complement_f16"][s]) for s in counts)
            assert replay_error <= cfg["incumbent_replay_max_metric_error"]
            mask_match = all(counts[s].tolist() == ref["categories"][cat]["mask_metrics"][s]["pixel_counts"] + ref["categories"][cat]["mask_metrics"][s]["image_counts"] for s in counts)
            assert mask_match
    quant_error = max(abs(metrics["ungated_f32"][s] - metrics["ungated_f16"][s]) for s in ("all", "regular", "shift"))
    result = {"passed": quant_error <= cfg["quantization_max_absolute_metric_error"], "category": cat, "seed": seed,
              "images": len(rows), "aupro_005": metrics, "hard_replay_max_absolute_error": replay_error,
              "quantization_max_absolute_error": quant_error, "mask_sha_and_counts_match": mask_match}
    baseline.write_json(Path(directory) / f"seed{seed}" / cat / "evaluation.json", result)
    baseline.results.commit()
    return result


def verdict(rows, p, seed, cats):
    cfg, metrics = p["contract"], {c: rows[c]["aupro_005"]["ungated_f16"] for c in cats}
    old = p["parent_result"]["seeds"][str(seed)]
    historical = p["historical_rules"]
    controls = {"incumbent": ({c: rows[c]["aupro_005"]["hard_f16"] for c in cats}, cfg["primary_decision"])}
    controls.update({n: ({c: old[c]["aupro_005"][n] for c in cats}, rule) for n, rule in historical.items()})
    gates = {n: decision({"replay_passed": True, "categories": {c: {"control": values[c], "candidate": metrics[c]} for c in cats}},
                          {"categories": cats, "decision": rule}) for n, (values, rule) in controls.items()}
    return {"passed": all(rows[c]["passed"] for c in cats) and all(g["passes_fusion_pilot"] for g in gates.values()), "gates": gates}


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def worker(task, p, directory, hourly):
    return attempt(p, directory, f"{task[0]}-s{task[1]}-score", 900, hourly, lambda: compute(task, p, directory))


@app.function(cpu=.125, memory=512, timeout=12000, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    cfg = p["contract"]
    tasks = [(c, s) for c in cfg["categories"] for s in cfg["seeds"]]
    slots = [("controller", 12000, rates["controller"])] + [(f"{c}-s{s}-score", 900, rates["cpu"]) for c, s in tasks]
    control = DurableControl(directory, policy=p["identity"], seconds=12000, reserve=lambda: reserve(p, directory, slots),
                             commit=baseline.results.commit, verify=lambda: source_gate(p))
    status = {"status": "running", "phase": "paired_cached_seed_confirmation"}

    def persist():
        baseline.results.reload()
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.results.commit()

    try:
        rows = control.run(tasks, key=lambda t: f"{t[0]}-s{t[1]}-score",
                           spawn=lambda t: worker.spawn(t, p, directory, rates["cpu"]).object_id,
                           get=lambda call, remaining: modal.FunctionCall.from_id(call).get(timeout=remaining),
                           worker_seconds=900, width=2, after_batch=persist)
        by_seed = {str(s): {c: rows[f"{c}-s{s}-score"] for c in cfg["categories"]} for s in cfg["seeds"]}
        all_gates = {s: verdict(r, p, int(s), cfg["categories"]) for s, r in by_seed.items()}
        extension = {s: verdict(r, p, int(s), cfg["extension_categories"]) for s, r in by_seed.items()}
        result = {"passed": all(g["passed"] for g in [*all_gates.values(), *extension.values()]), "seeds": by_seed,
                  "all_eight_gates": all_gates, "six_extension_gates": extension, "mode": cfg["mode"], "deployment_seed": 0,
                  "gpu_inference_repeated": False, "private_quality_evaluated": False, "private_gt_opened": 0, "production_promotion": False}
        baseline.write_json(Path(directory) / "result.json", result)
        status.update(status="completed", passed=result["passed"])
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1400])
    persist()
    return status


@app.local_entrypoint()
def main():
    from report_round11 import closed

    assert os.environ.get("MVI_MODAL_ACCOUNT") == "4"
    name = "configs/experiments/modal/round63-support-seeds-v1.json"
    cfg = read(baseline.REPO / name)
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    assert not (ROOT / STUDY / "launch.json").exists()
    seed0 = read(ROOT / "round61-support-gates/candidates.json")
    assert seed0["passed"] and seed0["seed0_winner"] == cfg["mode"] and seed0["verdicts"][cfg["mode"]]["eligible_seed0"]
    parent, parent_payload = closed("round26-seed-score-recovery")
    assert parent["result"]["passed"] and not parent["unresolved_started_reservations"]
    folder = ROOT / "round26-seed-score-recovery"
    rels = [c + "/inference.json" for c in cfg["categories"]] + [f"seed{s}/{c}/calibration.json" for c in cfg["categories"] for s in cfg["seeds"]]
    names = ("modal_round63_support_seeds.py", "research_support_gates.py", "server_selected_recipe.py", "modal_round16_scoring.py",
             "modal_pca_native_fusion.py", "modal_pca_native_fusion_report.py", "modal_full_common.py", "modal_round2_common.py",
             "modal_round14_common.py", "modal_head_common.py", "modal_baseline.py", "modal_pilot.py", "modal_durable_control.py")
    p = {"contract": cfg, "parent_payload": parent_payload, "parent_result": parent["result"],
         "parent_directory": read(folder / "launch.json")["remote_directory"], "metadata_sha256": {r: sha(folder / r) for r in rels},
         "seed0_result_sha256": sha(ROOT / "round61-support-gates/candidates.json"),
         "historical_rules": read(baseline.REPO / "configs/experiments/modal/round21-composition-family-v1.json")["decisions"],
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in names},
         "protocol_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    workspace = modal.Workspace.from_context()
    gross, live = float(workspace.billing.summary().metered_cost), workspace.billing.rates()
    upper = gross + cfg["budget_usd"] + cfg["future_egress_hold_usd"] + cfg["future_followup_hold_usd"] + cfg["overhead_reserve_usd"]
    assert upper <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    rates = {"cpu": 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (12030 * rates["controller"] + 16 * 930 * rates["cpu"]) / 3600
    assert planned <= cfg["budget_usd"]
    p["identity"] = fingerprint(p)
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "projected_upper_bound_usd": upper, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned, "projected_upper_bound_usd": upper, "gpu_calls": 0}))
