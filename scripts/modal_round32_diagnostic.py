"""Inspect all raw components and reconstruct both old and restored B without changing gates."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_durable_control import DurableControl
from modal_full_common import attempt, reserve
from modal_head_common import fingerprint
from modal_round14_common import read, sha, source_gate
from report_round11 import closed

ROOT = baseline.REPO / "reports/studies/modal"
STUDY = "round32-component-diagnostic"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def reconstruct(raw, sizes, index):
    import cv2
    import numpy as np
    from ad2_e21_fusion import quarter

    from inspector.models.base import postprocess_map
    from inspector.postproc.binarize import MaskRule

    parts = {}
    for name, value in raw.items():
        geometry = sizes[name]
        sigma = 0 if name == "native_cnn" else index["smoothing_sigma"]["tiled_knn" if name == "dino" else "patchcore"]
        full = postprocess_map(value.astype(np.float32), input_size=tuple(geometry["input"]), native_size=tuple(geometry["native"]), sigma=sigma)
        if name == "native_cnn":
            full = cv2.GaussianBlur(full.astype(np.float32), (0, 0), 4.)
        parts[name] = quarter(full) / index[{"dino": "dino_p95", "native_cnn": "native_cnn_p95", "mask_cnn": "legacy_cnn_p95"}[name]]
    base = np.maximum(parts["dino"], parts["native_cnn"])
    native = tuple(sizes["dino"]["native"])
    full = postprocess_map(np.maximum(parts["dino"], parts["mask_cnn"]), input_size=native, native_size=native, sigma=0.)
    policy = index["mask_policy"]
    return base, MaskRule(**policy["rule"]).apply(full, policy["threshold"])


def diagnose(p, directory):
    import gc

    import numpy as np
    import torch
    from modal_bundle_io import safe_relative
    from modal_full_models import category_index, classic_models, classic_predict
    from modal_full_protocol import relative_rms
    from modal_head_common import verified
    from modal_round16_scoring import array
    from PIL import Image

    from inspector.data.transforms import load_image

    os.chdir("/workspace")
    baseline.data.reload()
    fixture = p["fixture"]
    archive = Path("/results" + fixture["remote_path"])
    assert sha(archive) == fixture["sha256"] and archive.stat().st_size == fixture["bytes"]
    out = Path(directory) / "fixtures"
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            safe_relative(member.name)
            assert member.isfile() or (member.isdir() and member.name == "maps")
            assert member.name in ("fixtures.json", "maps") or member.name.startswith("maps/")
        tar.extractall(out, filter="data")
    info = read(out / "fixtures.json")
    assert len(info["records"]) == 12 and not info["private_rgb_opened"]
    results = []
    for cat in p["contract"]["categories"]:
        models, index = classic_models(p["bundles"]["classic"], cat)
        root, _ = category_index(p["bundles"]["classic"], cat)
        golden = {r["id"]: r for group in index["records"].values() for r in group}
        inputs = {r["path"]: r for r in p["files"][cat]}
        for row in [r for r in info["records"] if r["id"].startswith(cat + "/")]:
            path = out / row["path"]
            assert sha(path) == row["sha256"] and verified(path, row["key"])
            with np.load(path, allow_pickle=False) as z:
                old = {n: z[n].copy() for n in models}
            rgb = Path(p["data_root"]) / row["id"]
            assert sha(rgb) == inputs[row["id"]]["sha256"]
            image = load_image(rgb)
            raw, errors, shapes = {}, {}, {}
            for name, model in models.items():
                prediction = model.predict_raw(image)
                raw[name] = prediction.raw_map.astype(np.float16)
                shapes[name] = {"input": list(prediction.input_size), "native": list(prediction.native_size)}
                assert shapes[name] == row["sizes"][name]
                errors[name] = {"float16_bit_equal": np.array_equal(raw[name], old[name]),
                                "float16_relative_rms": relative_rms(raw[name], old[name]),
                                "unequal_float16_pixels": int(np.count_nonzero(raw[name] != old[name])),
                                "maximum_absolute_error": float(np.abs(raw[name].astype(np.float32) - old[name].astype(np.float32)).max())}
            frozen_b, frozen_mask = reconstruct(old, shapes, index)
            restored_b, restored_mask = reconstruct(raw, shapes, index)
            direct_b, direct_mask = classic_predict(models, index, image)
            expected = golden[row["id"]]
            reference = array(root, expected, "base")
            result = {"id": row["id"], "components": errors,
                      "old_raw_reconstructed_base_relative_rms": relative_rms(frozen_b, reference),
                      "new_raw_reconstructed_base_relative_rms": relative_rms(restored_b, reference),
                      "direct_wrapper_vs_reconstruction_relative_rms": relative_rms(direct_b, restored_b),
                      "direct_mask_vs_reconstructed_unequal_pixels": int(np.count_nonzero(direct_mask != restored_mask))}
            if "/test_public/" in row["id"]:
                binary = expected["binary"]
                assert sha(root / binary["path"]) == binary["sha256"]
                with Image.open(root / binary["path"]) as saved:
                    mask = np.asarray(saved) > 0
                result.update(old_raw_mask_unequal_pixels=int(np.count_nonzero(frozen_mask != mask)),
                              restored_mask_unequal_pixels=int(np.count_nonzero(restored_mask != mask)))
            results.append(result)
            print(row["id"] + ": raw component diagnostic complete", flush=True)
        del models
        gc.collect()
        torch.cuda.empty_cache()
    return {"passed": True, "operational_only": True, "quality_gate_waived": False, "records": results,
            "backend": {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "cuda": torch.version.cuda,
                        "cudnn_version": torch.backends.cudnn.version(), "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                        "tf32_cudnn": torch.backends.cudnn.allow_tf32, "deterministic_cudnn": torch.backends.cudnn.deterministic,
                        "fp16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction},
            "private_rgb_opened": 0, "public_gt_opened": 0, "new_fit": False}


@app.function(gpu="A10", cpu=4, memory=32768, timeout=360, volumes=baseline.mounts,
              env={"HF_HUB_OFFLINE": "1"}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def worker(p, directory, hourly):
    return attempt(p, directory, "diagnose", 360, hourly, lambda: diagnose(p, directory))


@app.function(cpu=.125, memory=512, timeout=1800, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    baseline.results.reload()
    slots = [("controller", 1800, rates["controller"]), ("diagnose", 360, rates["gpu"])]
    control = DurableControl(directory, policy=p["identity"], seconds=1800, reserve=lambda: reserve(p, directory, slots),
                             commit=baseline.results.commit, verify=lambda: source_gate(p))
    status = {"status": "running", "phase": "diagnose"}
    try:
        rows = control.run(["diagnose"], key=str, spawn=lambda _: worker.spawn(p, directory, rates["gpu"]).object_id,
                           get=lambda call, remaining: modal.FunctionCall.from_id(call).get(timeout=remaining), worker_seconds=360, width=1)
        baseline.results.reload()
        assert rows["diagnose"]["passed"]
        baseline.write_json(Path(directory) / "result.json", rows["diagnose"])
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1000])
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "2"
    failed, p = closed("round28-classic-profile")
    assert failed["result"] is None and failed["receipt"]["root_call"]["status"] == "failed"
    name = "configs/experiments/modal/round32-component-diagnostic-v1.json"
    cfg = read(baseline.REPO / name)
    p.update(contract=cfg, fixture=read(ROOT / "round31-fixture-transfer.json"))
    for n in ("modal_round32_diagnostic.py", "modal_bundle_io.py"):
        p["sources"][n] = sha(baseline.REPO / "scripts" / n)
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + cfg["budget_usd"] + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    rates = {"gpu": float(live["gpu_hour_cost_a10g"]) + 4 * float(live["cpu_hour_cost"]) + 32 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (390 * rates["gpu"] + 1830 * rates["controller"]) / 3600
    assert planned <= cfg["budget_usd"] and not (ROOT / STUDY / "launch.json").exists()
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint({k: v for k, v in p.items() if k != "identity"})
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned}))
