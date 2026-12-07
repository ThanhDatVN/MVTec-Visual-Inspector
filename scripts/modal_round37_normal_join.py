"""CPU-only joint B replay; component-profile success alone grants no public eligibility."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_full_common import attempt, reserve
from modal_head_common import fingerprint
from modal_round14_common import read, sha, source_gate
from report_round11 import closed

ROOT = baseline.REPO / "reports/studies/modal"
STUDY = "round37-original-normal-join"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def join(p):
    import numpy as np
    from modal_deployment_equivalence import compare_base
    from modal_full_models import category_index
    from modal_round16_scoring import array

    rows = {}
    for cat in p["contract"]["categories"]:
        parts = {}
        for lane in ("legacy", "native"):
            parent = p["parents"][lane]
            root = Path("/results" + parent["directory"])
            assert sha(root / cat / "query.json") == parent["metadata_sha256"][cat]
            data = read(root / cat / "query.json")
            assert data["passed"] and data["warm_repeat_bit_equal"] and data["images"] == 3
            assert data["model_identity"] == parent["model_identity"]
            backend = data["backend"]
            assert "A10" in backend["gpu"] and not backend["tf32_matmul"]
            if lane == "legacy":
                assert not backend["cublas_workspace"] and not backend["deterministic_algorithms"] and backend["tf32_cudnn"]
            else:
                assert backend["cublas_workspace"] == ":4096:8" and backend["deterministic_algorithms"] and not backend["tf32_cudnn"]
            parts[lane] = (root, data["records"])
        golden_root, index = category_index(p["bundles"]["classic"], cat)
        records = index["records"]["validation"][:3]
        assert [r["id"] for r in parts["legacy"][1]] == [r["id"] for r in parts["native"][1]] == [r["id"] for r in records]
        checks = []
        for row, legacy, native in zip(records, parts["legacy"][1], parts["native"][1]):
            assert legacy["native"] == native["native"] == row["native"] and legacy["input_sha256"] == native["input_sha256"]
            base = np.maximum(array(parts["legacy"][0], legacy, "dino"), array(parts["native"][0], native, "native_cnn"))
            expected = array(golden_root, row, "base")
            checks.append({"id": row["id"], **compare_base(base, expected, row["native"])})
        rows[cat] = checks
    passed = all(row["delivery_equivalence_passed"] for rows_ in rows.values() for row in rows_)
    return {"passed": passed, "categories": rows, "normal_originals": 24, "all_bit_equal": all(r["bit_equal"] for a in rows.values() for r in a),
            "private_rgb_opened": 0, "public_rgb_opened": 0, "new_fit": False, "old_failed_profiles_preserved": True,
            "historical_1e7_gate_passed": all(r["historical_1e7_gate_passed"] for a in rows.values() for r in a),
            "acceptance": "normal-only float16 delivery equivalence v2, not bit identity",
            "public_queries_eligible": passed, "private_execution_eligible": False}


@app.function(cpu=4, memory=16384, timeout=300, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def run(p, directory, hourly):
    source_gate(p)
    reserve(p, directory, [("normal_join", 300, hourly)])
    baseline.write_json(Path(directory) / "calls.json", {})
    status = {"status": "running", "phase": "normal_join"}
    try:
        result = attempt(p, directory, "normal_join", 300, hourly, lambda: join(p))
        baseline.write_json(Path(directory) / "result.json", result)
        status.update(status="completed", phase="result", passed=result["passed"])
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1000])
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "2"
    parents = {}
    bundles = None
    for lane in ("legacy", "native"):
        study = "round36-" + lane + "-profile"
        completed, source = closed(study)
        assert completed["result"]["passed"] and completed["result"]["operational_only"]
        folder = ROOT / study
        cats = source["contract"]["categories"]
        parents[lane] = {"directory": read(folder / "launch.json")["remote_directory"], "model_identity": source["model_identity"],
                         "metadata_sha256": {c: sha(folder / c / "query.json") for c in cats}}
        bundles = source["bundles"]
    name = "configs/experiments/modal/round37-original-normal-join-v2.json"
    cfg = read(baseline.REPO / name)
    p = {"contract": cfg, "parents": parents, "bundles": bundles,
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in ("modal_round37_normal_join.py", "modal_full_common.py", "modal_full_models.py",
                     "modal_full_protocol.py", "modal_deployment_equivalence.py", "modal_round2_common.py", "modal_round14_common.py", "modal_round16_scoring.py", "modal_head_common.py", "modal_baseline.py")}}
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + cfg["budget_usd"] + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    hourly = 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"])
    assert 330 * hourly / 3600 <= cfg["budget_usd"] and not (ROOT / STUDY / "launch.json").exists()
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint(p)
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = run.spawn(p, directory, hourly)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "planned_usd": 330 * hourly / 3600,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": 330 * hourly / 3600}))
