"""Bounded normal-only covariance/debias and directed linear mapping profile."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_full_common import attempt, reserve
from modal_head_common import fingerprint
from modal_round14_common import read, sha, source_gate

STUDY = "round65-normal-recovery"
ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def compute(p, directory):
    import numpy as np
    import torch
    from modal_dinov3_7b_maps import setup
    from modal_round4_features import eig_fit
    from modal_round60_probe_core import (
        box_for,
        feature_maps,
        perturb,
        procedural,
        sampled_centered,
        supports,
        variance_diagnostic,
    )
    from modal_round62_math import paired_moments, project_moments, reduced_rank
    from modal_streaming_moments import merge_moments

    from inspector.data.transforms import load_image

    cfg, started = p["contract"], time.perf_counter()
    torch.manual_seed(0)
    toy_x = torch.randn(103, 5, device="cuda", dtype=torch.float64) + 1e6
    toy_y = toy_x @ torch.randn(5, 3, device="cuda", dtype=torch.float64)
    state = None
    for a0, a1 in ((0, 7), (7, 60), (60, 103)):
        state = paired_moments(state, toy_x[a0:a1], toy_y[a0:a1])
    centered_x, centered_y = toy_x - toy_x.mean(0), toy_y - toy_y.mean(0)
    oracle_xy = centered_x.T @ centered_y
    moment_error = float(((state[4] - oracle_xy).square().mean() / oracle_xy.square().mean()).sqrt())
    assert moment_error <= cfg["numerical_gates"]["moment_covariance_tolerance"]
    fixture = {"streamed_cross_covariance_relative_rms": moment_error}
    # Verify all planned normal paths and roles before model creation.
    all_rows = {}
    for cat in cfg["categories"]:
        entries = {r["id"]: r for r in p["manifests"][cat]["entries"]}
        validation = sorted((r for r in entries.values() if r["split"] == "validation" and not r["label"]), key=lambda r: r["id"])[:3]
        ids = p["normal_ids"][cat]
        assert len(ids) == len(set(ids)) == 64 and len(validation) == 3
        assert all(entries[i]["split"] == "train" for i in ids)
        assert len(p["roles"][cat]["fit"]) == 48 and set(p["roles"][cat]["fit"]) <= set(ids)
        rows = [entries[i] for i in ids] + validation
        assert not set(ids) & {r["id"] for r in validation}
        for row in rows:
            assert not row["label"] and row["mask"] is None and row["split"] in ("train", "validation")
            assert sha(Path(p["data_root"]) / cat / "data" / row["id"]) == row["sha256"]
        all_rows[cat] = rows
    print("All registered normal paths/roles verified", flush=True)
    model, forwards = setup(p), 0

    def forward(image):
        nonlocal forwards
        if time.perf_counter() - started > 550:
            raise RuntimeError("normal profile soft deadline; no automatic retry")
        values, grid = feature_maps(model, image, cfg["teacher_layers"])
        forwards += 1
        assert forwards <= cfg["forward_upper_bound"]
        return values, grid

    pool, held = {layer: [] for layer in ("38", "39")}, []
    for size in cfg["positional_basis"]["geometries_wh"]:
        for mode in ("flat", "noise", "blur"):
            raw, _ = forward(procedural(size, 0, mode))
            for layer in pool:
                pool[layer].append(sampled_centered(raw[layer]))
            del raw
        raw, _ = forward(procedural(size, 1, "blur"))
        held.append({layer: sampled_centered(raw[layer]) for layer in pool})
        del raw
    nuisance, procedural_checks = {}, {}
    for layer in pool:
        torch.manual_seed(0)
        _, _, v = torch.pca_lowrank(torch.cat(pool[layer]), q=144, center=False, niter=2)
        q = torch.linalg.qr(v[:, :32].double(), mode="reduced").Q
        old_fractions = [float((h[layer].double() @ q).square().sum() / h[layer].double().square().sum()) for h in held]
        # R60 variance_diagnostic re-centers the sampled rows after full-image centering.
        # Reuse that unchanged definition instead of comparing uncentered second moments.
        fractions = [variance_diagnostic(h[layer], q.float(), q.float(), [32])["projection_fraction"]["32"]["pooled"] for h in held]
        expected = p["r60_summary"]["positional"][layer]["heldout_mean_variance_fraction"]
        error = abs(float(np.mean(fractions)) - expected)
        nuisance[layer] = q
        procedural_checks[layer] = {"heldout_mean_fraction": float(np.mean(fractions)), "r60_replay_absolute_error": error,
                                    "r62_uncentered_fraction": float(np.mean(old_fractions)),
                                    "r62_uncentered_replay_error": abs(float(np.mean(old_fractions)) - expected),
                                    "orthogonality_error": float((q.T @ q - torch.eye(32, device="cuda")).abs().max())}
        baseline.write_json(Path(directory) / "result.json", {"passed": False, "partial": True,
                            "phase": "procedural_replay", "procedural_checks": procedural_checks})
        baseline.results.commit()
        assert error <= cfg["positional_basis"]["heldout_fraction_replay_tolerance"], f"layer{layer}: centered replay error={error}"
        assert procedural_checks[layer]["orthogonality_error"] <= cfg["numerical_gates"]["basis_orthogonality_tolerance"]
    del pool, held
    output = {"procedural_checks": procedural_checks, "gpu_fixture": fixture, "categories": {}}

    def scores(raw, fitted, dtype):
        values = {layer: x.to(dtype) for layer, x in raw.items()}
        result = {}
        for mode in ("raw", "debiased"):
            layers = []
            for layer in ("38", "39"):
                mean, basis = fitted[mode][layer]
                q = nuisance[layer].to(dtype)
                x = values[layer]
                if mode == "debiased":
                    x = x - (x @ q) @ q.T
                xc = x - mean.to(dtype)
                u = basis.to(dtype)
                layers.append((xc - (xc @ u) @ u.T).square().sum(-1))
            result[mode] = (layers[0] + layers[1]) / 2
        for mode, source in (("directed", "33"), ("self", "17")):
            mx, my, a, b = fitted[mode]
            prediction = ((values[source] - mx.to(dtype)) @ a.to(dtype)) @ b.to(dtype) + my.to(dtype)
            result[mode] = (values["17"] - prediction).square().sum(-1)
        return result

    for cat in cfg["categories"]:
        folder = Path(directory) / cat
        folder.mkdir(parents=True, exist_ok=True)
        moments, paired = dict.fromkeys(("38", "39")), None
        fit_seconds = time.perf_counter()
        for i, row in enumerate(all_rows[cat][:64]):
            image = load_image(Path(p["data_root"]) / cat / "data" / row["id"])
            raw, _ = forward(image)
            for layer in moments:
                moments[layer] = merge_moments(moments[layer], raw[layer].double())
            if row["id"] in p["roles"][cat]["fit"]:
                paired = paired_moments(paired, raw["33"].double(), raw["17"].double())
            del raw
            if i % 16 == 0:
                print(f"{cat}: normal covariance {i + 1}/64", flush=True)
        arrays = {}
        for layer, (n, mean, m2) in moments.items():
            arrays.update({"late" + layer + "_count": np.array(n), "late" + layer + "_mean": mean.cpu().numpy(), "late" + layer + "_m2": m2.cpu().numpy()})
        n, mx, my, xx, xy, yy = paired
        arrays.update({"paired_count": np.array(n), "paired_mean33": mx.cpu().numpy(), "paired_mean17": my.cpu().numpy(),
                       "paired_xx": xx.cpu().numpy(), "paired_xy": xy.cpu().numpy(), "paired_yy": yy.cpu().numpy()})
        moment_path = folder / "normal-moments.npz"
        np.savez(moment_path, **arrays)
        del arrays
        fitted, checks = {"raw": {}, "debiased": {}}, {}
        for layer, moment in moments.items():
            nlate, mean, m2 = moment
            pm, pc = project_moments(mean, m2 / (nlate - 1), nuisance[layer])
            for mode, state in (("raw", moment), ("debiased", (nlate, pm, pc * (nlate - 1)))):
                fitted_mean, basis, _, check = eig_fit(state, cfg["numerical_gates"]["moment_covariance_tolerance"])
                fitted[mode][layer] = (fitted_mean, basis)
                checks[mode + layer] = check
        cxx, cxy, cyy = xx / (n - 1), xy / (n - 1), yy / (n - 1)
        rank = cfg["directed"]["rank"]
        a, b, ridge = reduced_rank(cxx, cxy, rank, cfg["directed"]["ridge_trace_fraction"], torch)
        fitted["directed"] = (mx, my, a, b)
        eigenvalues, u = torch.linalg.eigh(cyy)
        u = u[:, -rank:].contiguous()
        self_ridge = cfg["directed"]["ridge_trace_fraction"] * cyy.trace() / len(cyy)
        shrink = eigenvalues[-rank:] / (eigenvalues[-rank:] + self_ridge)
        fitted["self"] = (my, my, u, shrink[:, None] * u.T)
        fit_seconds = time.perf_counter() - fit_seconds
        del moments, paired, xx, xy, yy, cxx, cxy, cyy, pc, m2
        checks["directed"] = {"rank": rank, "ridge": float(ridge), "paired_native_tokens": n,
                              "self_ridge": float(self_ridge), "self_control": "Same reduced-rank ridge estimator17->17; eigensystem closed form",
                              "same_parameter_storage_per_arm": 2 * 4096 * rank + 2 * 4096}
        arrays = {"nuisance" + layer: q.cpu().numpy() for layer, q in nuisance.items()}
        for mode in ("raw", "debiased"):
            for layer, (mean, basis) in fitted[mode].items():
                arrays.update({mode + layer + "_mean": mean.cpu().numpy(), mode + layer + "_basis": basis.cpu().numpy()})
        for mode in ("directed", "self"):
            arrays.update({mode + "_" + key: v.cpu().numpy() for key, v in zip(("mx", "my", "a", "b"), fitted[mode])})
        fit_path = folder / "normal-fitted.npz"
        np.savez(fit_path, **arrays)
        del arrays
        evaluation = []
        for row in all_rows[cat][64:]:
            image = load_image(Path(p["data_root"]) / cat / "data" / row["id"])
            raw, grid = forward(image)
            if not output["categories"] and not evaluation:
                repeat, _ = forward(image)
                repeat_error = max(float((raw[layer].float() - repeat[layer].float()).abs().max()) for layer in raw)
                assert repeat_error <= cfg["numerical_gates"]["repeat_max_absolute_error"]
                output["warm_repeat_max_absolute_error"] = repeat_error
                del repeat
            torch.cuda.synchronize()
            tick = time.perf_counter()
            oracle = scores(raw, fitted, torch.float64)
            torch.cuda.synchronize()
            oracle_seconds = time.perf_counter() - tick
            tick = time.perf_counter()
            fast = scores(raw, fitted, torch.float32)
            torch.cuda.synchronize()
            fast_seconds = time.perf_counter() - tick
            errors = {m: float(((fast[m].double() - oracle[m]).square().mean() / oracle[m].square().mean().clamp_min(1e-20)).sqrt()) for m in oracle}
            assert max(errors.values()) <= cfg["numerical_gates"]["float32_score_relative_rms_max"]
            baseline_rms = {m: float(v.square().mean().sqrt()) for m, v in oracle.items()}
            interventions = []
            for side in cfg["profile"]["sizes_pixels"]:
                box = box_for(image.shape, cfg["profile"]["position_fraction_xy"], side)
                changed, _ = forward(perturb(image, box))
                actual = scores(changed, fitted, torch.float32)
                masks = supports(grid, box)
                local = torch.as_tensor(masks["local"], device="cuda")
                interventions.append({"size": side, "standardized_local_score_increment":
                                      {m: float((actual[m].double()[local] - oracle[m][local]).mean()) / max(baseline_rms[m], 1e-20) for m in oracle}})
                del changed, actual
            changed, _ = forward(np.clip(image.astype(np.float32) * 1.05, 0, 255).astype(np.uint8))
            lit = scores(changed, fitted, torch.float32)
            lighting = {m: float((lit[m].double() - oracle[m]).square().mean().sqrt()) / max(baseline_rms[m], 1e-20) for m in oracle}
            evaluation.append({"id": row["id"], "oracle_score_seconds": oracle_seconds, "float32_score_seconds": fast_seconds,
                               "float32_relative_rms": errors, "baseline_score_rms": baseline_rms,
                               "synthetic": interventions, "lighting_standardized_rms_change": lighting})
            del raw, changed, oracle, fast, lit
        result = {"passed": True, "fit_originals_late": 64, "fit_originals_directed_self": 48, "validation_originals": 3,
                  "checks": checks, "fit_seconds": fit_seconds, "normal_profile": evaluation,
                  "saved_moments": {"path": str(moment_path), "bytes": moment_path.stat().st_size, "sha256": sha(moment_path)},
                  "saved_fitted": {"path": str(fit_path), "bytes": fit_path.stat().st_size, "sha256": sha(fit_path)},
                  "private_eligible": False, "public_quality_evaluated": False}
        baseline.write_json(folder / "profile.json", result)
        output["categories"][cat] = result
        baseline.write_json(Path(directory) / "result.json", {**output, "passed": False, "partial": True, "forwards": forwards})
        baseline.results.commit()
        del fitted
    output.update(passed=True, partial=False, forwards=forwards, seconds=time.perf_counter()-started,
                  public_anomaly_images_opened=0, public_gt_opened=0, private_images_opened=0, private_eligible=False)
    json.dumps(output, allow_nan=False)
    return output


@app.function(gpu="H100", cpu=4, memory=65536, timeout=600, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def run(p, directory, hourly):
    source_gate(p)
    reserve(p, directory, [("normal-mechanisms", 600, hourly)])
    baseline.write_json(Path(directory) / "calls.json", {})
    status = {"status": "running", "phase": "normal_covariance_and_directed_profile"}
    def diagnosed():
        try:
            return compute(p, directory)
        except Exception as exc:
            import traceback

            path = Path(directory) / "result.json"
            failure = read(path) if path.exists() else {}
            failure.update(passed=False, error=type(exc).__name__ + ":" + str(exc), traceback=traceback.format_exc(limit=8))
            baseline.write_json(path, failure)
            baseline.results.commit()
            raise
    try:
        value = attempt(p, directory, "normal-mechanisms", 600, hourly, diagnosed)
        baseline.write_json(Path(directory) / "result.json", value)
        status.update(status="completed", passed=True)
    except Exception as exc:
        import traceback

        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1200], traceback=traceback.format_exc(limit=8))
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "3"
    name = "configs/experiments/modal/round65-normal-recovery-v1.json"
    cfg = read(baseline.REPO / name)
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    assert not (ROOT / STUDY / "launch.json").exists()
    r60 = read(ROOT / "round60-native-mechanism/mechanism-summary.json")
    assert r60["opens_debiased_pca_ablation"] and r60["opens_directed_layer_ablation"]
    old = read(ROOT / "round7-nn/launch.json")["payload"]
    roles = read(ROOT / "round13-four-head-screen/launch.json")["payload"]["roles"]
    workspace = modal.Workspace.from_context()
    gross, live = float(workspace.billing.summary().metered_cost), workspace.billing.rates()
    upper = gross + cfg["budget_usd"] + cfg["future_followup_hold_usd"] + cfg["overhead_reserve_usd"] + cfg["retained_failed_envelope_usd"]
    assert upper <= 30
    hourly = float(live["gpu_hour_cost_h100"]) + 4 * float(live["cpu_hour_cost"]) + 64 * float(live["mem_gib_hour_cost"])
    assert hourly * 630 / 3600 <= cfg["budget_usd"]
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    names = ("modal_round65_normal_recovery.py", "modal_round62_math.py", "modal_round60_probe_core.py", "modal_dinov3_7b_maps.py",
             "modal_round4_features.py", "modal_streaming_moments.py", "modal_full_common.py", "modal_round2_common.py",
             "modal_round14_common.py", "modal_head_common.py", "modal_baseline.py", "modal_pilot.py")
    p = {"contract": cfg, "r60_summary": r60, "prepared": old["prepared"], "data_root": old["data_root"],
         "failed_parent": {"study": "round62-normal-mechanisms", "launch_sha256": sha(ROOT / "round62-normal-mechanisms/launch.json"),
                           "final_sha256": sha(ROOT / "round62-normal-mechanisms/final-billing-and-apps.json")},
         "normal_ids": {c: old["normal_ids"][c] for c in cfg["categories"]}, "roles": {c: roles[c] for c in cfg["categories"]},
         "manifests": {c: old["manifests"][c] for c in cfg["categories"]},
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in names},
         "protocol_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    p["identity"] = fingerprint(p)
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = run.spawn(p, directory, hourly)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "planned_usd": hourly * 630 / 3600,
                        "budget_guard": {"gross_before_usd": gross, "projected_upper_bound_usd": upper, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": hourly * 630 / 3600, "projected_upper_bound_usd": upper}))
