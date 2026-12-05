"""Version adapter for pre-checkpoint masks; preserve failed export and its ledger."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import modal
import modal_baseline as baseline
import modal_round16_reference as reference
from modal_head_common import fingerprint, verified
from modal_round2_common import frozen_baseline_paths
from modal_round4_common import attempt, reserve_slots
from modal_round14_common import read, sha

STUDY = "round16-reference-recovery"
ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def export(p, directory):
    import numpy as np
    from ad2_e21_fusion import p95, quarter
    from PIL import Image

    from inspector.evaluate import SplitPredictions
    from inspector.models.base import postprocess_map
    from inspector.postproc.binarize import MaskRule

    # Preserve the original policy/key/directory, so verified completed shards remain usable.
    output = "/results" + p["original_export_directory"]
    original_read, original_copy, original_save = reference.read, shutil.copyfile, reference.save_npz

    def compatible_read(path):
        path = Path(path)
        if path.exists() or path.name != "category-complete.json":
            return original_read(path)
        cat = path.parent.name
        assert cat in p["mask_sources"]["composition_contract"]["categories"]
        old = original_read(path.parent.parent / "result.json")
        assert fingerprint(old) == p["legacy_composition_identity"]
        audit = old["audit"][cat]
        base, manifest, _, frozen = frozen_baseline_paths(cat, p["controls"][cat])
        val = [SplitPredictions.load(frozen / m, "validation", root=base / "data") for m in ("tiled_knn", "patchcore")]
        sigmas = [manifest["reference"][m]["spec"]["evaluation"]["smoothing_sigma"] for m in ("tiled_knn", "patchcore")]
        norms = [p95(v, s) for v, s in zip(val, sigmas)]
        tests = [SplitPredictions.load(frozen / m, "test_public", root=base / "data") for m in ("tiled_knn", "patchcore")]
        assert tests[0].ids == tests[1].ids
        rule = MaskRule(**audit["rule"])
        files = {}
        for i, (a, b, native) in enumerate(zip(tests[0].native_maps(sigmas[0]), tests[1].native_maps(sigmas[1]), tests[0].native_sizes)):
            fused = np.maximum(quarter(a) / norms[0], quarter(b) / norms[1])
            binary = rule.apply(postprocess_map(fused, input_size=native, native_size=native, sigma=0.), audit["threshold"])
            rel = f"control/masks/{i:04d}.png"
            with Image.open(path.parent / rel) as image:
                assert np.array_equal(binary, np.asarray(image) > 0)
            files[rel] = sha(path.parent / rel)
        baseline.write_json(Path(directory) / (cat + "-legacy-mask-audit.json"),
                            {"passed": True, "images": len(files), "all_masks_equal_frozen_rule_on_unquantized_fusion": True,
                             "original_marker_absent": True, "global_result_identity": p["legacy_composition_identity"]})
        return {"rows": old["rows"][cat], "audit": audit, "files": files}

    def cached_copy(source, target, *args, **kwargs):
        if Path(target).exists() and sha(source) == sha(target):
            return target
        return original_copy(source, target, *args, **kwargs)

    def cached_save(path, arrays, key):
        if not verified(path, key):
            original_save(path, arrays, key)

    reference.read, reference.save_npz, shutil.copyfile = compatible_read, cached_save, cached_copy
    try:
        original = {**p, "identity": p["original_policy_identity"]}
        result = reference.export(original, output)
        result.update(reference_directory=p["original_export_directory"], original_failed_stage_preserved=True)
        return result
    finally:
        reference.read, reference.save_npz, shutil.copyfile = original_read, original_save, original_copy


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def worker(p, directory, hourly):
    return attempt(p, directory, "recover", 900, hourly, lambda: export(p, directory))


@app.function(cpu=.125, memory=512, timeout=2400, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    reserve_slots(p, directory, [("controller", 2400, rates["controller"]), ("recover", 900, rates["cpu"])])
    status = {"status": "running", "phase": "compatibility"}
    try:
        job = worker.spawn(p, directory, rates["cpu"])
        baseline.write_json(Path(directory) / "calls.json", {"recover": job.object_id})
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.results.commit()
        result = job.get()
        baseline.results.reload()
        baseline.write_json(Path(directory) / "result.json", result)
        status.update(status="completed", phase="result", passed=result["passed"])
    except Exception as exc:
        status.update(status="failed", error=str(exc)[:1500])
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    from report_round11 import closed

    assert os.environ.get("MVI_MODAL_ACCOUNT") == "1"
    stage, p = closed("round16-reference-export")
    assert not stage["unresolved_started_reservations"] and stage["receipt"]["root_call"]["status"] == "failed"
    old = read(ROOT / "round16-reference-export/launch.json")
    cfg = read(baseline.REPO / "configs/experiments/modal/round16-reference-recovery-v1.json")
    p.update(contract=cfg, original_export_directory=old["remote_directory"], original_policy_identity=p["identity"],
             legacy_composition_identity=read(ROOT / "full-mask-screen/launch.json")["payload"]["old_composition_identity"])
    p["sources"]["modal_round16_recovery.py"] = sha(__file__)
    p["identity"] = fingerprint({k: v for k, v in p.items() if k != "identity"})
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + .1 + .2 + 2 <= 25
    rates = old["rates"]
    assert rates["cpu"] == 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"])
    planned = old["planned_usd"]
    assert planned <= .1 and not (ROOT / STUDY / "launch.json").exists()
    name = "configs/experiments/modal/round16-reference-recovery-v1.json"
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned, "budget_guard": {"gross_before_usd": gross,
                        "new_cap_usd": .1, "transfer_cap_usd": .2, "reserve_usd": 2, "main_cap_usd": 25}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned}))
