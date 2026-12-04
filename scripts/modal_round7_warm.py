"""R30b: account for cold initialization before the unchanged3.2s steady gate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint
from modal_round7_common import attempt, reserve_slots
from modal_round7_common import make_payload as original_payload
from modal_round7_nn import compute, evaluate, preflight_compute
from modal_round7_nn import smoke_compute as measure_profile

STUDY = "round7-nn-warm"
ROOT = baseline.REPO / "reports/studies/modal" / STUDY
app = modal.App("mvi-round7-nn-warm", image=baseline.image)


def make_payload(names):
    payload, rates, audit = original_payload([*names, "modal_round7_warm.py"])
    cfg_path = baseline.REPO / "configs/experiments/modal/round7-nn-warm-v1.json"
    cfg = json.loads(cfg_path.read_text())
    old = payload["contract"]
    assert {k: v for k, v in cfg.items() if k not in ("stage", "smoke_recovery")} == {
        k: v for k, v in old.items() if k != "stage"
    }
    parent = baseline.REPO / "reports/studies/modal/round7-nn"
    final = json.loads((parent / "final-billing-and-apps.json").read_text())
    assert (
        final["root_call"]["status"] == "completed"
        and final["root_call"]["phase"] == "stopped_smoke_gate"
    )
    assert (
        all(final["source_checks"].values())
        and final["apps"]
        and all(int(a["tasks"]) == 0 for a in final["apps"])
    )
    budget = json.loads((parent / "budget-ledger.json").read_text())
    payload.update(
        contract=cfg,
        predecessor_result_sha256=hashlib.sha256((parent / "result.json").read_bytes()).hexdigest(),
    )
    payload["identity"] = fingerprint({k: v for k, v in payload.items() if k != "identity"})
    audit["predecessor"] = {
        "study": "round7-nn",
        "active_estimate_usd": budget["measured_active_usd"],
        "held_reservations_usd": budget["held_reservations_usd"],
        "scope": "Original stop retained. No old reservation is reused; new cap includes a repeated bounded smoke.",
    }
    return payload, rates, audit


def smoke_compute(payload, directory):
    measure_profile(payload, directory)
    cold = json.loads((Path(directory) / "smoke.json").read_text())
    baseline.write_json(Path(directory) / "cold-smoke.json", cold)
    baseline.results.commit()
    # One fixed warm-up pass, then one full measured pass. No best-of-N timing selection.
    result = measure_profile(payload, directory)
    warm = json.loads((Path(directory) / "smoke.json").read_text())
    warm["warmup_policy"] = (
        "One complete normal-only warm-up pass; unchanged3.2s maximum over all four measured probes. Cold overhead remains recorded and covered by startup reserve."
    )
    baseline.write_json(Path(directory) / "smoke.json", warm)
    baseline.results.commit()
    return result


@app.function(
    cpu=4,
    memory=16384,
    timeout=300,
    volumes=baseline.mounts,
    min_containers=0,
    max_containers=1,
    scaledown_window=2,
    retries=0,
)
def preflight(payload, directory, hourly):
    return attempt(
        payload, directory, "preflight", 300, hourly, lambda: preflight_compute(payload, directory)
    )


@app.function(
    gpu="H100!",
    cpu=4,
    memory=65536,
    timeout=300,
    volumes=baseline.mounts,
    env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
    min_containers=0,
    max_containers=1,
    scaledown_window=2,
    retries=0,
)
def smoke(payload, directory, hourly):
    return attempt(
        payload, directory, "smoke", 300, hourly, lambda: smoke_compute(payload, directory)
    )


@app.function(
    gpu="H100!",
    cpu=4,
    memory=65536,
    timeout=600,
    volumes=baseline.mounts,
    env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
    min_containers=0,
    max_containers=2,
    scaledown_window=2,
    retries=0,
)
def normal(cat, payload, directory, hourly):
    return attempt(
        payload,
        directory,
        cat + "-normal",
        600,
        hourly,
        lambda: compute(cat, "validation", payload, directory),
    )


@app.function(
    gpu="H100!",
    cpu=4,
    memory=65536,
    timeout=600,
    volumes=baseline.mounts,
    env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
    min_containers=0,
    max_containers=2,
    scaledown_window=2,
    retries=0,
)
def public(cat, payload, directory, hourly):
    return attempt(
        payload,
        directory,
        cat + "-public",
        600,
        hourly,
        lambda: compute(cat, "test_public", payload, directory),
    )


@app.function(
    cpu=4,
    memory=16384,
    timeout=600,
    volumes=baseline.mounts,
    min_containers=0,
    max_containers=2,
    scaledown_window=2,
    retries=0,
)
def score(cat, payload, directory, hourly):
    return attempt(
        payload, directory, cat + "-score", 600, hourly, lambda: evaluate(cat, payload, directory)
    )


@app.function(
    cpu=0.125,
    memory=512,
    timeout=18000,
    volumes=baseline.mounts,
    min_containers=0,
    max_containers=1,
    scaledown_window=2,
    retries=0,
)
def pipeline(payload, directory, rates):
    cfg, folder = payload["contract"], Path(directory)
    slots = [
        ("controller", 18000, rates["controller"]),
        ("preflight", 300, rates["cpu"]),
        ("smoke", 300, rates["gpu"]),
    ]
    slots += [(c + "-normal", 600, rates["gpu"]) for c in cfg["categories"]]
    slots += [(c + "-public", 600, rates["gpu"]) for c in cfg["categories"]]
    slots += [(c + "-score", 600, rates["cpu"]) for c in cfg["categories"]]
    reserve_slots(payload, directory, slots)
    status, calls = {"status": "running", "phase": "preflight"}, {}

    def persist():
        baseline.write_json(folder / "status.json", status)
        baseline.write_json(folder / "calls.json", calls)
        baseline.results.commit()

    def one(fn, stage, rate):
        job = fn.spawn(payload, directory, rate)
        calls[stage] = job.object_id
        status["phase"] = stage
        persist()
        row = job.get()
        baseline.results.reload()
        return row

    def batch(fn, phase, rate):
        status["phase"] = phase
        jobs = {c: fn.spawn(c, payload, directory, rate) for c in cfg["categories"]}
        calls.update({c + "-" + phase: j.object_id for c, j in jobs.items()})
        persist()
        rows, errors = {}, []
        for c, job in jobs.items():
            try:
                rows[c] = job.get()
            except Exception as exc:
                errors.append(c + ": " + str(exc)[:300])
        baseline.results.reload()
        if errors:
            raise RuntimeError("; ".join(errors))
        return rows

    def stop(phase):
        baseline.write_json(
            folder / "result.json",
            {
                "status": "completed",
                "phase": phase,
                "passed": False,
                "public_evaluated": False,
                "production_promotion": False,
            },
        )
        status.update(status="completed", phase=phase, passed=False)
        persist()
        return status

    try:
        persist()
        if not one(preflight, "preflight", rates["cpu"])["passed"]:
            return stop("stopped_preflight_gate")
        if not one(smoke, "smoke", rates["gpu"])["passed"]:
            return stop("stopped_smoke_gate")
        normals = batch(normal, "normal", rates["gpu"])
        if not all(r["passed"] for r in normals.values()):
            return stop("stopped_normal_gate")
        batch(public, "public", rates["gpu"])
        rows = batch(score, "score", rates["cpu"])
        from modal_pca_native_fusion_report import decision

        pairs = {
            c: {"control": r["aupro_005"]["raw"], "candidate": r["aupro_005"]["directional"]}
            for c, r in rows.items()
        }
        primary = decision({"replay_passed": True, "categories": pairs}, cfg)
        anchor_pairs = {
            c: {"control": r["aupro_005"]["pca"], "candidate": r["aupro_005"]["directional"]}
            for c, r in rows.items()
        }
        anchor_cfg = {
            **cfg,
            "decision": {
                "macro_aupro_delta_min": 0,
                "worst_category_aupro_delta_min": -0.02,
                "regular_shift_macro_delta_min": 0,
            },
        }
        anchor_gate = decision({"replay_passed": True, "categories": anchor_pairs}, anchor_cfg)
        scalar_delta = sum(
            r["aupro_005"]["directional"]["all"] - r["aupro_005"]["scalar"]["all"]
            for r in rows.values()
        ) / len(rows)
        passed = (
            primary["passes_fusion_pilot"]
            and anchor_gate["passes_fusion_pilot"]
            and scalar_delta >= 0.003
        )
        result = {
            "status": "completed",
            "public_evaluated": True,
            "categories": rows,
            "primary_gate": primary,
            "pca_anchor_gate": anchor_gate,
            "macro_directional_minus_scalar": scalar_delta,
            "directionality_gate": scalar_delta >= 0.003,
            "passed": passed,
            "fusion_evaluated": False,
            "production_promotion": False,
        }
        baseline.write_json(folder / "result.json", result)
        status.update(status="completed", phase="result", passed=passed)
    except Exception as exc:
        status.update(status="failed", error=str(exc)[:1400])
    persist()
    return status


@app.local_entrypoint()
def main():
    names = [
        "modal_round7_nn.py",
        "modal_round7_common.py",
        "modal_round7_reference.py",
        "modal_fixed_reference_nn.py",
        "modal_directional_residual.py",
        "modal_local_subspaces.py",
        "modal_round4_features.py",
        "modal_dinov3_7b_maps.py",
        "modal_streaming_moments.py",
        "modal_pca_native_fusion.py",
        "modal_pca_native_fusion_report.py",
        "ad2_e21_fusion.py",
    ]
    payload, rates, audit = make_payload(names)
    planned = (
        rates["gpu"] * (330 + 4 * 630) / 3600
        + rates["cpu"] * (330 + 2 * 630) / 3600
        + rates["controller"] * 18030 / 3600
    )
    if planned > 5 or (ROOT / "launch.json").exists():
        raise ValueError("cap exceeded or existing launch")
    directory = "/results/" + STUDY + "/" + payload["identity"][:20]
    call = pipeline.spawn(payload, directory, rates)
    baseline.write_json(
        ROOT / "launch.json",
        {
            "remote_directory": directory.removeprefix("/results"),
            "call_id": call.object_id,
            "payload": payload,
            "rates": rates,
            "planned_usd": planned,
            "budget_guard": audit,
        },
    )
    print(json.dumps({"call_id": call.object_id, "planned_usd": planned, "cap_usd": 5}))
