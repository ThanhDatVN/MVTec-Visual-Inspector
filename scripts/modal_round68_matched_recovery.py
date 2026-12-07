"""Normal-gated finite native scorer family; public query only, no private inputs."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_durable_control import DurableControl
from modal_full_common import attempt, reserve
from modal_head_common import fingerprint
from modal_round14_common import read, sha, source_gate

STUDY = "round68-matched-recovery"
ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def compute(cat, split, p, directory):
    import numpy as np
    import torch
    from modal_dinov3_7b_maps import setup
    from modal_full_protocol import relative_rms
    from modal_local_subspaces import residual_grid, to_quarter
    from modal_round4_features import backend_identity
    from modal_round7_common import pca_fit
    from modal_round7_nn import calibration
    from modal_round60_probe_core import feature_maps
    from modal_round66_models import (
        calibrated,
        load_models,
        residuals,
    )

    from inspector.data.transforms import load_image

    cfg, old, started = p["contract"], p["legacy"], time.perf_counter()
    baseline.data.reload()
    folder = Path(directory) / cat
    folder.mkdir(parents=True, exist_ok=True)
    seconds = cfg["execution"]["normal_seconds" if split == "validation" else "public_seconds"]
    model = setup(p)
    entries = {r["id"]: r for r in old["manifests"][cat]["entries"]}
    forward_count, query_seconds = 0, []

    def forward(ident, expected_split):
        nonlocal forward_count
        if time.perf_counter() - started > seconds - 30:
            raise RuntimeError("registered worker soft deadline")
        entry = entries[ident]
        assert entry["split"] == expected_split and (expected_split == "test_public" or not entry["label"])
        path = Path(old["data_root"]) / cat / "data" / ident
        assert sha(path) == entry["sha256"]
        image = load_image(path)
        raw, grid = feature_maps(model, image, cfg["teacher_layers"])
        forward_count += 1
        row = {"id": ident, "native": [image.shape[1], image.shape[0]], "padded": [grid[0]*16, grid[1]*16],
               "grid": list(grid), "input_sha256": entry["sha256"], "label": entry["label"]}
        return raw, grid, row

    if split == "validation":
        fit_path = folder / "fitted.npz"
        assert sha(folder / "fit.json") == p["copied"][cat]["fit_json_sha256"]
        fit = read(folder / "fit.json")
        assert sha(fit_path) == fit["sha256"] == p["copied"][cat]["model_sha256"]
        models, nuisance = load_models(fit_path, fit["layout"])
        checks = fit["checks"]
        assert all(max(c["orthogonality_error"], c["probe_error"]) <= cfg["normal_gate"]["pca_orthogonality_max"] for c in checks["raw_expanded"])
        legacy_spaces, legacy_info = pca_fit(cat, old, backend_identity())
        legacy_errors = []
        for ident in old["normal_order"][cat][:3]:
            raw, grid, row = forward(ident, "validation")
            actual = residuals(raw, {"global_raw": models["global_raw"]}, nuisance, grid, torch.float32)["global_raw"]
            expected = residual_grid([raw["38"], raw["39"]], legacy_spaces, grid).cpu().numpy()
            errors = [relative_rms(to_quarter(actual[li, 0], row["padded"], row["native"]),
                                   to_quarter(expected[li, 0], row["padded"], row["native"])) for li in range(2)]
            assert max(errors) <= cfg["normal_gate"]["legacy_h100_raw_relative_rms_max"], f"{cat}: legacy H100 RMS={errors}"
            legacy_errors.append({"id": ident, "relative_rms": errors})
        del legacy_spaces, raw, actual, expected
        assert set(models) == set(cfg["arms"])
        fit.update(reused_r66_fit_json_sha256=p["copied"][cat]["fit_json_sha256"], legacy_normal_replay=legacy_errors)
        baseline.write_json(folder / "fit.json", fit)
        baseline.results.commit()
        layer_maps = dict.fromkeys(models)
        records, oracle_errors = [], []
        for i, ident in enumerate(old["normal_order"][cat]):
            raw, grid, row = forward(ident, "validation")
            scored = residuals(raw, models, nuisance, grid, torch.float32)
            if i < 3:
                oracle = residuals(raw, models, nuisance, grid, torch.float64)
                errors = {name: relative_rms(scored[name].reshape(-1, scored[name].shape[-1]), oracle[name].reshape(-1, oracle[name].shape[-1])) for name in models}
                assert max(errors.values()) <= cfg["normal_gate"]["float32_relative_rms_max"], str(errors)
                oracle_errors.append({"id": ident, "relative_rms": errors})
                del oracle
            path = folder / "validation" / (fingerprint(ident)[:24] + ".npz")
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, **scored)
            row.update(path=path.relative_to(Path(directory)).as_posix(), sha256=sha(path))
            records.append(row)
            for name, value in scored.items():
                if layer_maps[name] is None:
                    layer_maps[name] = [[] for _ in range(value.shape[0])]
                for li in range(value.shape[0]):
                    layer_maps[name][li].append(to_quarter(value[li].min(0), row["padded"], row["native"]))
            del raw, scored
        scales = {name: {"layers": [calibration(a, records) for a in layers]} for name, layers in layer_maps.items()}
        del layer_maps
        aggregate_maps = {name: [] for name in models}
        for row in records:
            with np.load(Path(directory) / row["path"], allow_pickle=False) as z:
                for name in models:
                    aggregate_maps[name].append(calibrated(z[name], row, {**scales[name], "aggregate": 1.}))
        for name, maps in aggregate_maps.items():
            scales[name]["aggregate"] = calibration(maps, records)
            assert all(np.isfinite(v) and v > 0 for v in [*scales[name]["layers"], scales[name]["aggregate"]])
        del aggregate_maps
        old_scales = [*legacy_info["p95"]["layers"], legacy_info["p95"]["aggregate"]]
        new_scales = [*scales["global_raw"]["layers"], scales["global_raw"]["aggregate"]]
        scale_error = max(abs(a/b-1) for a, b in zip(new_scales, old_scales))
        assert scale_error <= cfg["normal_gate"]["legacy_h100_raw_relative_rms_max"], f"normal scale relerror={scale_error}; old={old_scales}; new={new_scales}"
        result = {"passed": True, "category": cat, "records": records, "scales": scales, "oracle_errors": oracle_errors,
                  "legacy_normal_replay": legacy_errors, "legacy_normal_scale_max_relative_error": scale_error,
                  "fit": fit, "forward_count": forward_count, "seconds": time.perf_counter()-started,
                  "public_anomaly_images_opened": 0, "private_images_opened": 0, "existing_fit_reused": True, "new_fit_originals": 0}
        baseline.write_json(folder / "normal.json", result)
        baseline.write_json(folder / "profile.json", result)
    else:
        assert all(read(Path(directory) / c / "normal.json")["passed"] for c in cfg["categories"])
        normal = read(folder / "normal.json")
        fit_path = folder / "fitted.npz"
        assert sha(fit_path) == normal["fit"]["sha256"]
        models, nuisance = load_models(fit_path, normal["fit"]["layout"])
        replays = []
        for saved in normal["records"][:2]:
            raw, grid, row = forward(saved["id"], "validation")
            value = residuals(raw, models, nuisance, grid, torch.float32)
            path = Path(directory) / saved["path"]
            assert sha(path) == saved["sha256"]
            with np.load(path, allow_pickle=False) as z:
                errors = {n: relative_rms(calibrated(value[n], row, normal["scales"][n]), calibrated(z[n], row, normal["scales"][n])) for n in models}
            assert max(errors.values()) <= cfg["normal_gate"]["float32_relative_rms_max"]
            replays.append({"id": saved["id"], "relative_rms": errors})
        records = []
        for i, ident in enumerate(old["public_order"][cat]):
            tick = time.perf_counter()
            raw, grid, row = forward(ident, "test_public")
            value = residuals(raw, models, nuisance, grid, torch.float32)
            maps = {name: calibrated(r, row, normal["scales"][name]) for name, r in value.items()}
            assert set(maps) == set(cfg["arms"])
            path = folder / "test_public" / (fingerprint(ident)[:24] + ".npz")
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, **maps)
            row.update(path=path.relative_to(Path(directory)).as_posix(), sha256=sha(path))
            records.append(row)
            query_seconds.append(time.perf_counter()-tick)
            if i % 40 == 0:
                print(f"{cat}: eight fixed native scorers {i + 1}/{len(old['public_order'][cat])}", flush=True)
            del raw, value, maps
        result = {"passed": True, "category": cat, "records": records, "normal_reload_replay": replays,
                  "forward_count": forward_count, "query_seconds": query_seconds, "seconds": time.perf_counter()-started,
                  "private_images_opened": 0, "public_gt_opened": 0}
        baseline.write_json(folder / "inference.json", result)
        baseline.write_json(folder / "query.json", result)
    baseline.results.commit()
    return {"passed": True, "category": cat, "seconds": result["seconds"]}


def package(p, directory):
    categories, paths, model_metadata = {}, [], {}
    for cat in p["contract"]["categories"]:
        query = read(Path(directory) / cat / "inference.json")
        assert query["passed"]
        categories[cat] = query["records"]
        normal = read(Path(directory) / cat / "normal.json")
        assert normal["passed"]
        model_metadata[cat] = {"normal_sha256": sha(Path(directory) / cat / "normal.json"),
                               "models_sha256": normal["fit"]["sha256"], "inference_sha256": sha(Path(directory) / cat / "inference.json")}
        for row in query["records"]:
            path = Path(directory) / row["path"]
            assert sha(path) == row["sha256"]
            paths.append(path)
    index = {"payload_identity": p["identity"], "images": sum(map(len, categories.values())), "categories": categories,
             "arms": p["contract"]["arms"], "model_metadata": model_metadata}
    assert index["images"] == 264
    index_path = Path(directory) / "index.json"
    baseline.write_json(index_path, index)
    archive = Path(directory) / "public-maps.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=1) as tar:
        for path in [index_path, *paths]:
            tar.add(path, arcname=path.relative_to(Path(directory)).as_posix(), recursive=False)
    assert archive.stat().st_size <= p["contract"]["max_public_archive_bytes"]
    return {"passed": True, "images": 264, "archive": {"path": archive.name, "bytes": archive.stat().st_size,
            "sha256": sha(archive), "index_sha256": sha(index_path)}, "model_metadata": model_metadata,
            "private_eligible": False, "public_quality_evaluated": False}


def diagnosed(cat, split, p, directory):
    try:
        return compute(cat, split, p, directory)
    except Exception as exc:
        import traceback

        baseline.write_json(Path(directory) / cat / "profile.json", {"passed": False, "split": split,
                            "error": type(exc).__name__ + ":" + str(exc), "traceback": traceback.format_exc(limit=8)})
        baseline.results.commit()
        raise


def copy_completed(p, directory):
    from modal_bundle_io import safe_relative

    source = Path("/results" + p["failed_parent_directory"])
    count = 0
    for cat in p["contract"]["categories"]:
        expected = p["copied"][cat]
        fit_path = source / cat / "fit.json"
        assert sha(fit_path) == expected["fit_json_sha256"]
        fit = read(fit_path)
        files = [(cat + "/fit.json", expected["fit_json_sha256"]), (cat + "/fitted.npz", fit["sha256"])]
        if cat == "sheet_metal":
            normal_path = source / cat / "normal.json"
            assert sha(normal_path) == expected["normal_json_sha256"]
            normal = read(normal_path)
            assert normal["passed"] and normal["fit"]["sha256"] == fit["sha256"]
            files += [(cat + "/normal.json", expected["normal_json_sha256"])] + [(r["path"], r["sha256"]) for r in normal["records"]]
        for relative, digest in files:
            safe_relative(relative)
            src, dest = source / relative, Path(directory) / relative
            assert src.resolve().is_relative_to(source.resolve()) and dest.resolve().is_relative_to(Path(directory).resolve())
            assert not src.is_symlink() and not dest.is_symlink() and sha(src) == digest
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
            assert sha(dest) == digest
            count += 1
    baseline.results.commit()
    return {"passed": True, "files_copied_sha_verified": count, "new_fit_originals": 0, "private_images_opened": 0}


@app.function(cpu=4, memory=16384, timeout=300, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def copy_worker(p, directory, hourly):
    return attempt(p, directory, "copy-completed", 300, hourly, lambda: copy_completed(p, directory))


@app.function(gpu="H100", cpu=4, memory=65536, timeout=480, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def normal_worker(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-normal", 480, hourly, lambda: diagnosed(cat, "validation", p, directory))


@app.function(gpu="H100", cpu=4, memory=65536, timeout=300, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def public_worker(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-public", 300, hourly, lambda: diagnosed(cat, "test_public", p, directory))


@app.function(cpu=4, memory=16384, timeout=300, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pack_worker(p, directory, hourly):
    return attempt(p, directory, "pack", 300, hourly, lambda: package(p, directory))


@app.function(cpu=.125, memory=512, timeout=10800, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    cats = p["contract"]["categories"]
    slots = [("controller", 10800, rates["controller"]), ("pack", 300, rates["cpu"]), ("copy-completed", 300, rates["cpu"])]
    slots += [("wallplugs-normal", 480, rates["gpu"])] + [(c + "-public", 300, rates["gpu"]) for c in cats]
    control = DurableControl(directory, policy=p["identity"], seconds=10800, reserve=lambda: reserve(p, directory, slots),
                             commit=baseline.results.commit, verify=lambda: source_gate(p))
    status = {"status": "running", "phase": "normal"}

    def persist():
        baseline.results.reload()
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.results.commit()

    def get(call, remaining):
        result = modal.FunctionCall.from_id(call).get(timeout=remaining)
        assert result["passed"]
        return result

    try:
        control.run(["copy-completed"], key=str, spawn=lambda _: copy_worker.spawn(p, directory, rates["cpu"]).object_id,
                    get=get, worker_seconds=300, width=1, after_batch=persist)
        control.run(["wallplugs"], key=lambda c: c + "-normal", spawn=lambda c: normal_worker.spawn(c, p, directory, rates["gpu"]).object_id,
                    get=get, worker_seconds=480, width=2, after_batch=persist)
        status["phase"] = "public"
        persist()
        control.run(cats, key=lambda c: c + "-public", spawn=lambda c: public_worker.spawn(c, p, directory, rates["gpu"]).object_id,
                    get=get, worker_seconds=300, width=2, after_batch=persist)
        status["phase"] = "pack"
        persist()
        rows = control.run(["pack"], key=str, spawn=lambda _: pack_worker.spawn(p, directory, rates["cpu"]).object_id,
                           get=get, worker_seconds=300, width=1, after_batch=persist)
        baseline.write_json(Path(directory) / "result.json", rows["pack"])
        status.update(status="completed", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1400])
    persist()
    return status


@app.local_entrypoint()
def main():
    from report_round11 import closed

    assert os.environ.get("MVI_MODAL_ACCOUNT") == "3"
    name = "configs/experiments/modal/round68-matched-recovery-v1.json"
    cfg = read(baseline.REPO / name)
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    assert not (ROOT / STUDY / "launch.json").exists()
    parent, original = closed("round66-matched-native")
    assert parent["receipt"]["root_call"]["status"] == "failed" and parent["receipt"]["root_call"]["phase"] == "normal"
    family_name = "configs/experiments/modal/round66-matched-native-v1.json"
    family = read(baseline.REPO / family_name)
    for key in ("categories", "arms", "eligible_arms", "tie_preference", "normal_ranks", "rank_policy", "centroids", "normal_calibration", "teacher_layers", "query_precision", "normal_gate", "primary_decision", "component_decision", "matched_decision", "additional_component_contrasts", "selection"):
        assert cfg[key] == family[key]
    replay = read(ROOT / "round66-matched-native/local-replay.json")
    assert replay["passed"] and replay["pinned"]["config"] == sha(baseline.REPO / family_name)
    for key, filename in (("evaluator", "research_native_ablation.py"), ("metric", "research_paired_aupro.py")):
        assert replay["pinned"][key] == sha(baseline.REPO / "scripts" / filename)
    old = original["legacy"]
    copied = {}
    for cat in cfg["categories"]:
        fit_path = ROOT / "round66-matched-native" / cat / "fit.json"
        fit = read(fit_path)
        copied[cat] = {"fit_json_sha256": sha(fit_path), "model_sha256": fit["sha256"]}
        if cat == "sheet_metal":
            normal_path = ROOT / "round66-matched-native" / cat / "normal.json"
            assert read(normal_path)["passed"]
            copied[cat]["normal_json_sha256"] = sha(normal_path)
    workspace = modal.Workspace.from_context()
    gross, live = float(workspace.billing.summary().metered_cost), workspace.billing.rates()
    upper = gross + sum(cfg[k] for k in ("budget_usd", "egress_hold_usd", "retained_failed_envelope_usd", "future_other_hold_usd", "overhead_reserve_usd"))
    assert upper <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    rates = {"gpu": float(live["gpu_hour_cost_h100"]) + 4 * float(live["cpu_hour_cost"]) + 64 * float(live["mem_gib_hour_cost"]),
             "cpu": 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (510*rates["gpu"] + 2*330*rates["gpu"] + 2*330*rates["cpu"] + 10830*rates["controller"])/3600
    assert planned <= cfg["budget_usd"]
    names = ("modal_round68_matched_recovery.py", "modal_round66_matched_native.py", "modal_round66_models.py", "modal_round60_probe_core.py", "modal_dinov3_7b_maps.py",
             "modal_round4_features.py", "modal_round7_common.py", "modal_round7_nn.py", "modal_local_subspaces.py", "modal_streaming_moments.py",
             "modal_full_protocol.py", "modal_full_common.py", "modal_round2_common.py", "modal_round14_common.py", "modal_head_common.py",
             "modal_baseline.py", "modal_pilot.py", "modal_durable_control.py", "research_native_ablation.py",
             "research_native_ablation_recovery.py", "research_paired_aupro.py")
    p = {"contract": cfg, "legacy": old, "prepared": old["prepared"], "baseline_replay": replay,
         "normal_parent": original["normal_parent"], "copied": copied,
         "failed_parent_directory": read(ROOT / "round66-matched-native/launch.json")["remote_directory"],
         "failed_parent_launch_sha256": sha(ROOT / "round66-matched-native/launch.json"),
         "family_contract_sha256": sha(baseline.REPO / family_name),
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in names},
         "protocol_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    p["identity"] = fingerprint(p)
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "projected_upper_bound_usd": upper, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned, "projected_upper_bound_usd": upper}))
